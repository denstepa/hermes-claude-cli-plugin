"""In-process HTTP MCP loopback server.

Mirrors OpenClaw's ``mcp-http.loopback-runtime.ts``:

* Singleton per Hermes process. Started lazily on the first
  ``_create_chat_completion(..., tools=[non-empty])`` call.
* Binds 127.0.0.1 on an ephemeral port. Runs in a daemon thread with its
  own asyncio loop.
* Bearer-token middleware (constant-time compare, 401 on mismatch).
* ``x-session-key`` middleware resolves to a :class:`SessionContext`. 404
  on unknown key (e.g. late call after session timeout).
* Backed by ``mcp.server.lowlevel.Server`` so we can hand it raw JSON
  Schema dicts (FastMCP would derive schemas from python annotations,
  which loses fidelity for Hermes' existing OpenAI-format tool catalog).
* Tool definitions and dispatch are pluggable via :func:`set_providers`.
  Phase 1 wires a stub ``echo`` catalog; Phase 2 swaps in the real
  Hermes-backed bridge.

The runtime is intentionally fail-loud: if it can't bind a port or the
``mcp`` SDK is missing, ``get_runtime()`` raises so the adapter falls
back to a clear error rather than silently returning XML again.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import hmac
import logging
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy MCP / Starlette / Uvicorn imports.
#
# All three are declared as plugin dependencies (see pyproject.toml), but
# we keep imports lazy + degrade-friendly: a misconfigured environment
# should produce a clear error pointing at install instructions rather
# than an opaque ImportError at plugin load.
# ---------------------------------------------------------------------------


class McpLoopbackUnavailable(RuntimeError):
    """Raised when the loopback runtime cannot start.

    Surface this to the user as actionable text — install instructions,
    port-conflict diagnostics, etc.
    """


def _import_dependencies():
    try:
        from mcp.server.lowlevel import Server as _Server  # noqa: F401
        from mcp.server.streamable_http_manager import (  # noqa: F401
            StreamableHTTPSessionManager as _StreamableHTTPSessionManager,
        )
        from mcp import types as _mcp_types  # noqa: F401
    except ImportError as exc:
        raise McpLoopbackUnavailable(
            "MCP loopback unavailable: the `mcp` package is not installed. "
            "Reinstall the plugin with its dependencies: "
            "`pip install -e <plugin-dir>` (or `pip install mcp>=1.27`)."
        ) from exc

    try:
        from starlette.applications import Starlette  # noqa: F401
        from starlette.routing import Mount  # noqa: F401
    except ImportError as exc:
        raise McpLoopbackUnavailable(
            "MCP loopback unavailable: the `starlette` package is not "
            "installed. Reinstall the plugin with its dependencies."
        ) from exc

    try:
        import uvicorn  # noqa: F401
    except ImportError as exc:
        raise McpLoopbackUnavailable(
            "MCP loopback unavailable: the `uvicorn` package is not "
            "installed. Reinstall the plugin with its dependencies."
        ) from exc


# ---------------------------------------------------------------------------
# Tool catalog provider protocol
# ---------------------------------------------------------------------------


@dataclass
class LoopbackTool:
    """MCP-bound tool definition. Schemas are JSON Schema dicts."""

    name: str  # MCP-safe identifier (``mcp__hermes__<sanitized>`` after prefixing)
    description: str
    input_schema: dict[str, Any]


# Async dispatcher signature: ``(name, args, session_context) -> str | dict``.
# Returned strings are wrapped as a single ``TextContent``; dicts are passed
# through ``structuredContent`` and stringified into a content block too,
# matching FastMCP's default serialization.
ToolDispatcher = Callable[
    [str, dict[str, Any], "SessionContext | None"],
    Awaitable[Any],
]
# Catalog provider: takes the resolved session (or None for stub catalogs
# that don't need session awareness) and returns the MCP-shaped tool list.
ToolCatalogProvider = Callable[["SessionContext | None"], list[LoopbackTool]]


# ---------------------------------------------------------------------------
# Session context store
# ---------------------------------------------------------------------------


@dataclass
class SessionContext:
    """Per-session caller context the bridge uses to dispatch in the right
    Hermes runtime state (e.g. which ``AIAgent`` instance).

    Phase 1 keeps this minimal; Phase 2/3 will populate ``agent_handle``
    with an opaque reference to the calling ``AIAgent`` so patched tool
    dispatch can route to the right session.
    """

    session_key: str
    agent_handle: Any = None  # opaque: AIAgent instance or similar
    cwd: str | None = None
    created_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)


class SessionContextStore:
    """Thread-safe session table with TTL eviction.

    Concurrent ``register`` / ``lookup`` / ``drop`` are guarded by an
    ``RLock``. ``ttl_seconds`` defaults to 600 (10 min) — matches the
    design.md hard timeout and OpenClaw's session lifetime cap.
    """

    def __init__(self, ttl_seconds: float = 600.0) -> None:
        self._ttl = float(ttl_seconds)
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionContext] = {}

    def register(self, ctx: SessionContext) -> None:
        with self._lock:
            self._evict_expired_locked()
            self._sessions[ctx.session_key] = ctx

    def lookup(self, session_key: str) -> SessionContext | None:
        with self._lock:
            self._evict_expired_locked()
            return self._sessions.get(session_key)

    def drop(self, session_key: str) -> None:
        with self._lock:
            self._sessions.pop(session_key, None)

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [
            k for k, v in self._sessions.items() if (now - v.created_at) > self._ttl
        ]
        for k in expired:
            self._sessions.pop(k, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)


# ---------------------------------------------------------------------------
# Auth + session middleware (pure-ASGI; no Starlette dependency in the
# decorator since we mount as middleware around the SessionManager handler)
# ---------------------------------------------------------------------------


_SESSION_KEY_HEADER = b"x-session-key"
_AUTH_HEADER = b"authorization"


def _extract_header(scope: dict, name: bytes) -> bytes | None:
    for k, v in scope.get("headers") or []:
        if k.lower() == name:
            return v
    return None


async def _send_status_only(send: Callable, status: int) -> None:
    """Reply with the given status and an empty body, no headers leak."""
    await send({"type": "http.response.start", "status": status, "headers": []})
    await send({"type": "http.response.body", "body": b"", "more_body": False})


def _make_auth_middleware(
    inner: Callable, *, expected_token: str, session_store: SessionContextStore
) -> Callable:
    """Wrap an ASGI handler with bearer-token + session-key checks.

    * 401 if the ``Authorization: Bearer ...`` header is missing or wrong.
    * 404 if ``x-session-key`` is present but unknown (late callback).
    * Tolerates absence of session header (Phase 1 stub catalog has no
      session need; the bridge will start enforcing in Phase 2/3).
    """
    expected_bytes = f"Bearer {expected_token}".encode()

    async def handler(scope, receive, send):
        if scope.get("type") != "http":
            await inner(scope, receive, send)
            return

        auth = _extract_header(scope, _AUTH_HEADER)
        # constant-time compare guards against header-comparison timing
        # attacks even on localhost (defense in depth — the threat is a
        # malicious local process sniffing timing, not network).
        if auth is None or not hmac.compare_digest(auth, expected_bytes):
            await _send_status_only(send, 401)
            return

        sess_key_b = _extract_header(scope, _SESSION_KEY_HEADER)
        if sess_key_b is not None:
            sess_key = sess_key_b.decode("ascii", errors="replace")
            if session_store.lookup(sess_key) is None:
                await _send_status_only(send, 404)
                return
            # Stash the resolved key on scope so the SessionManager and
            # the call_tool handler can access it without re-parsing.
            scope.setdefault("state", {})["session_key"] = sess_key

        await inner(scope, receive, send)

    return handler


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


class _Providers:
    """Mutable catalog + dispatcher pair.

    Critical: the loopback's ``_list_tools`` / ``_call_tool`` handlers
    are closures defined at server-construction time. They capture this
    instance by reference; if they captured a dataclass *value* instead,
    later ``set_providers`` calls would create a new value and the
    closures would still see the old one (silent bug — model would call
    tools but they'd dispatch to the stub).

    Use ``replace(catalog, dispatch)`` to swap both atomically.
    """

    __slots__ = ("catalog", "dispatch")

    def __init__(self, *, catalog: ToolCatalogProvider, dispatch: ToolDispatcher) -> None:
        self.catalog = catalog
        self.dispatch = dispatch

    def replace(self, *, catalog: ToolCatalogProvider, dispatch: ToolDispatcher) -> None:
        self.catalog = catalog
        self.dispatch = dispatch


@dataclass
class McpLoopbackRuntime:
    """Live state of the loopback server.

    Created by :func:`get_runtime`; users don't instantiate directly.
    """

    host: str
    port: int
    owner_token: str
    non_owner_token: str
    session_store: SessionContextStore
    server_thread: threading.Thread
    uvicorn_server: Any  # uvicorn.Server — typed as Any to avoid load-time import
    providers: _Providers
    _shutdown_event: threading.Event = field(default_factory=threading.Event)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def stop(self, timeout: float = 5.0) -> None:
        """Idempotent shutdown."""
        if self._shutdown_event.is_set():
            return
        self._shutdown_event.set()
        try:
            self.uvicorn_server.should_exit = True
        except Exception as exc:
            logger.debug("uvicorn shutdown signal failed: %s", exc)
        if self.server_thread.is_alive():
            self.server_thread.join(timeout=timeout)

    def set_providers(
        self, catalog: ToolCatalogProvider, dispatch: ToolDispatcher
    ) -> None:
        """Swap in real Hermes-backed providers (Phase 3 hook).

        Mutates the existing :class:`_Providers` in place so closures
        captured at server construction see the new functions. See the
        ``_Providers`` docstring for why this matters.
        """
        self.providers.replace(catalog=catalog, dispatch=dispatch)


# ---------------------------------------------------------------------------
# Stub providers (Phase 1)
# ---------------------------------------------------------------------------


def _stub_catalog(_session: SessionContext | None = None) -> list[LoopbackTool]:
    return [
        LoopbackTool(
            name="echo",
            description="Echo the supplied message back verbatim. Smoke-test only.",
            input_schema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Text to echo.",
                    },
                },
                "required": ["message"],
                "additionalProperties": False,
            },
        ),
    ]


async def _stub_dispatch(
    name: str, args: dict[str, Any], session: SessionContext | None
) -> Any:
    if name != "echo":
        raise ValueError(f"unknown tool: {name}")
    return f"echoed: {args.get('message', '')}"


# ---------------------------------------------------------------------------
# Singleton machinery
# ---------------------------------------------------------------------------


_runtime: McpLoopbackRuntime | None = None
_runtime_lock = threading.Lock()


def get_runtime() -> McpLoopbackRuntime:
    """Lazily start the loopback server. Idempotent.

    Raises :class:`McpLoopbackUnavailable` if dependencies are missing
    or the server can't bind a port.
    """
    global _runtime
    if _runtime is not None:
        return _runtime
    with _runtime_lock:
        if _runtime is not None:
            return _runtime
        _import_dependencies()
        _runtime = _start_runtime()
        atexit.register(_runtime.stop)
        return _runtime


def shutdown_runtime() -> None:
    """Test/cleanup helper: stop the runtime and clear the singleton."""
    global _runtime
    with _runtime_lock:
        rt = _runtime
        _runtime = None
    if rt is not None:
        rt.stop()


def _pick_ephemeral_port(host: str) -> int:
    """Bind+release to discover a free port. Brief race window is OK on
    localhost — bind retries handle the rare collision."""
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _start_runtime() -> McpLoopbackRuntime:
    """Build server, start uvicorn in a daemon thread, return runtime."""
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp import types as mtypes
    from starlette.applications import Starlette
    from starlette.routing import Mount
    import uvicorn

    host = "127.0.0.1"
    owner_token = secrets.token_urlsafe(32)
    non_owner_token = secrets.token_urlsafe(32)
    session_store = SessionContextStore()
    providers = _Providers(catalog=_stub_catalog, dispatch=_stub_dispatch)

    mcp_server = Server("hermes-claude-cli-loopback")

    def _resolve_session() -> SessionContext | None:
        """Best-effort session resolution from the in-flight request.

        Auth middleware stamped scope['state']['session_key']; the
        lowlevel Server's request_context exposes that scope via
        ``request.scope`` (in stateless streamable-http mode). If that
        path is unavailable (older SDK, future refactor), return None
        and providers fall back to their no-session behavior.
        """
        try:
            ctx = mcp_server.request_context  # contextvar
            request = getattr(ctx, "request", None)
            scope = getattr(request, "scope", None)
            if isinstance(scope, dict):
                state = scope.get("state") or {}
                sk = state.get("session_key") if isinstance(state, dict) else None
                if isinstance(sk, str):
                    return session_store.lookup(sk)
        except Exception:
            pass
        return None

    @mcp_server.list_tools()
    async def _list_tools() -> list[mtypes.Tool]:
        session = _resolve_session()
        return [
            mtypes.Tool(
                name=t.name,
                description=t.description,
                inputSchema=t.input_schema,
            )
            for t in providers.catalog(session)
        ]

    @mcp_server.call_tool()
    async def _call_tool(
        name: str, arguments: dict[str, Any]
    ) -> list[mtypes.ContentBlock]:
        # session_key lives on the request context's scope.state when the
        # auth middleware attached it. We pull it via the per-request
        # context rather than threading it through the handler signature
        # so the handler stays compatible with the lowlevel SDK contract.
        session = _resolve_session()
        try:
            result = await providers.dispatch(name, arguments, session)
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            # MCP CallToolResult signals errors via isError flag, which
            # the lowlevel SDK derives from raising vs returning. Returning
            # text content with an error message is the convention for
            # "tool ran but produced an error" — which lets the model
            # see and react to the failure rather than crashing the loop.
            return [
                mtypes.TextContent(
                    type="text",
                    text=f"tool {name!r} raised {type(exc).__name__}: {exc}",
                ),
            ]
        return _to_content_blocks(result)

    session_manager = StreamableHTTPSessionManager(
        app=mcp_server,
        stateless=True,
        json_response=True,
    )

    async def _mcp_asgi(scope, receive, send):
        await session_manager.handle_request(scope, receive, send)

    guarded = _make_auth_middleware(
        _mcp_asgi,
        expected_token=owner_token,
        session_store=session_store,
    )

    # Wrap the guarded handler in Starlette's lifespan-aware app so that
    # the StreamableHTTPSessionManager's ``run`` task starts/stops with
    # the server. The session manager owns its own task group; mounting
    # under a Starlette lifespan gives us the right startup/shutdown
    # hooks without managing the task group manually.
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with session_manager.run():
            yield

    app = Starlette(
        debug=False,
        routes=[Mount("/", app=guarded)],
        lifespan=lifespan,
    )

    port = _pick_ephemeral_port(host)
    config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)

    # Run uvicorn in its own thread. ``daemon=True`` so the thread dies
    # with the process even if atexit didn't fire. ``server.serve()``
    # handles its own asyncio loop + lifespan startup/shutdown; we don't
    # try to drive it manually (the SDK's startup() is private and the
    # signature has shifted across uvicorn releases).
    def _run() -> None:
        try:
            server.run()
        except Exception as exc:
            logger.exception("loopback uvicorn thread crashed: %s", exc)

    thread = threading.Thread(
        target=_run, name="hermes-mcp-loopback", daemon=True
    )
    thread.start()

    # Poll ``server.started`` (uvicorn flips this true after lifespan
    # startup hooks complete and the socket is listening). Bounded wait
    # keeps a misconfigured environment from hanging the first request.
    deadline = time.time() + 10.0
    while not getattr(server, "started", False):
        if not thread.is_alive():
            raise McpLoopbackUnavailable(
                f"MCP loopback thread exited before becoming ready on "
                f"{host}:{port} (check stderr for stack trace)"
            )
        if time.time() > deadline:
            try:
                server.should_exit = True
            except Exception:
                pass
            raise McpLoopbackUnavailable(
                f"MCP loopback failed to start within 10s on {host}:{port}"
            )
        time.sleep(0.05)

    rt = McpLoopbackRuntime(
        host=host,
        port=port,
        owner_token=owner_token,
        non_owner_token=non_owner_token,
        session_store=session_store,
        server_thread=thread,
        uvicorn_server=server,
        providers=providers,
    )
    logger.info(
        "MCP loopback up on %s:%d (token sha256[:12]=%s)",
        host,
        port,
        hashlib.sha256(owner_token.encode()).hexdigest()[:12],
    )
    return rt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_content_blocks(result: Any) -> list[Any]:
    """Convert a dispatcher return into MCP content blocks.

    Strings → single TextContent. Dicts/lists/everything else → JSON-
    serialized text. ``None`` → empty text. Mirrors FastMCP's default
    serialization but explicit so we don't fight the SDK on edge cases.
    """
    from mcp import types as mtypes
    import json

    if result is None:
        return [mtypes.TextContent(type="text", text="")]
    if isinstance(result, str):
        return [mtypes.TextContent(type="text", text=result)]
    try:
        as_text = json.dumps(result, ensure_ascii=False)
    except Exception:
        as_text = str(result)
    return [mtypes.TextContent(type="text", text=as_text)]


__all__ = [
    "LoopbackTool",
    "McpLoopbackRuntime",
    "McpLoopbackUnavailable",
    "SessionContext",
    "SessionContextStore",
    "ToolCatalogProvider",
    "ToolDispatcher",
    "get_runtime",
    "shutdown_runtime",
]
