"""Claude Code CLI adapter.

Spawns ``claude -p ...`` to fulfill a Hermes ChatRequest. Auth is handled
externally by the ``claude`` binary (``~/.claude/.credentials.json``).

Two surfaces:

* :meth:`ClaudeCliAdapter.complete` — simple dict-in / dict-out contract
  used by the unit tests and for direct programmatic use.
* :meth:`ClaudeCliAdapter.chat.completions.create` — minimal OpenAI-client
  facade. Returns a SimpleNamespace when ``stream=False``, or a
  :class:`_FakeStreamIterator` when ``stream=True``. The fake stream emits
  one content chunk and one final ``finish_reason="stop"`` chunk so
  Hermes' streaming consumer is satisfied without a core-side patch.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

logger = logging.getLogger(__name__)


CLAUDE_CLI_MARKER_BASE_URL = "claude-cli://"

CLAUDE_CLI_ENV = "HERMES_CLAUDE_CLI_COMMAND"
DEFAULT_CLAUDE_CLI = "claude"

DEFAULT_TIMEOUT_SECONDS = 300

_MAX_STDIN_BYTES = 100 * 1024


# ---------------------------------------------------------------------------
# Environment scrub list
#
# Adapted from OpenClaw's ``extensions/anthropic/cli-shared.ts:24`` and
# extended for Hermes' own variables. The subprocess inherits the rest
# of the parent environment, but anything API-key-shaped gets stripped
# so subscription billing (``~/.claude/.credentials.json``) is the only
# auth path. Forgetting one of these would silently route a tools-mode
# call through the API provider instead of the user's Max subscription —
# the user paid twice and wouldn't know.
# ---------------------------------------------------------------------------

_CLAUDE_CLI_CLEAR_ENV = (
    # Anthropic-direct credentials. claude -p reads these and prefers them
    # over ~/.claude/.credentials.json. Stripping forces subscription auth.
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_URL",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    # Bedrock and Vertex routes — claude -p picks these up if present.
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "GOOGLE_APPLICATION_CREDENTIALS",
    # Hermes-specific knobs that would shift dispatch routing if they
    # leaked into claude's process environment (claude has its own
    # plugin discovery, settings, etc. and these would cross-contaminate).
    "HERMES_HOME",
    "HERMES_CONFIG",
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ClaudeCliError(Exception):
    """Base class for adapter errors. Hermes will format these for the user."""


class ClaudeCliNotInstalled(ClaudeCliError):
    def __init__(self, cmd: str):
        super().__init__(
            f"Could not find `{cmd}` on PATH. Install Claude Code:\n"
            "  npm install -g @anthropic-ai/claude-code\n"
            "  claude  # to log in"
        )
        self.command = cmd


class ClaudeCliTimeout(ClaudeCliError):
    def __init__(self, seconds: int):
        super().__init__(f"`claude -p ...` did not return within {seconds}s")
        self.seconds = seconds


class ClaudeCliFailed(ClaudeCliError):
    def __init__(self, *, returncode: int, stderr: str, stdout_head: str = ""):
        msg = f"claude exited {returncode}: {stderr or '(no stderr)'}"
        if stdout_head:
            msg += f"\n  stdout head: {stdout_head!r}"
        super().__init__(msg)
        self.returncode = returncode
        self.stderr = stderr
        self.stdout_head = stdout_head


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ClaudeCliResult:
    text: str
    cost_usd: float | None
    duration_ms: int | None
    session_id: str | None
    raw: dict[str, Any]


# ---------------------------------------------------------------------------
# Message flattening
# ---------------------------------------------------------------------------


def _render_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        return "(structured): " + json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def flatten_messages(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Collapse OpenAI-style messages into ``(prompt_for_stdin, system_prompt)``."""
    system_parts: list[str] = []
    transcript: list[str] = []

    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "").strip().lower()
        rendered = _render_content(raw.get("content"))

        if role == "system":
            if rendered:
                system_parts.append(rendered)
            continue

        if role in ("user", "assistant"):
            label = role.title()
        elif role == "tool":
            label = "Tool"
            tool_call_id = raw.get("tool_call_id")
            if tool_call_id:
                rendered = f"(tool_call_id={tool_call_id})\n{rendered}".strip()
        elif role:
            label = role.title()
        else:
            label = "Context"

        tool_calls = raw.get("tool_calls")
        if tool_calls:
            try:
                rendered = (rendered + "\n(tool_calls): "
                            + json.dumps(tool_calls, ensure_ascii=False)).strip()
            except Exception:
                pass

        if not rendered:
            continue

        transcript.append(f"{label}: {rendered}")

    system_prompt = "\n\n".join(p for p in system_parts if p).strip()
    prompt_text = "\n\n".join(transcript).strip()

    encoded = prompt_text.encode("utf-8")
    if len(encoded) > _MAX_STDIN_BYTES:
        original_size = len(encoded)
        prompt_text = encoded[-_MAX_STDIN_BYTES:].decode("utf-8", errors="ignore").lstrip()
        logger.warning(
            "claude-cli prompt truncated from %d to %d bytes",
            original_size, len(prompt_text.encode("utf-8")),
        )

    return prompt_text, system_prompt


# ---------------------------------------------------------------------------
# Fake stream iterator (replaces the soft-fork's "no streaming" core patch)
# ---------------------------------------------------------------------------


class _FakeStreamIterator:
    """OpenAI-shaped streaming iterator wrapping a single SimpleNamespace.

    Emits two chunks:

    1. A content chunk with ``delta.content`` = full message text.
    2. A final chunk with empty choices, ``finish_reason="stop"``, and
       ``usage`` populated. Mirrors the layout that
       ``run_agent._interruptible_streaming_api_call._call_chat_completions``
       expects: it relies on ``chunk.choices[0].delta.content``,
       ``chunk.choices[0].finish_reason``, and the trailing usage chunk.

    UX: there's no real token-by-token streaming — the user sees a spinner
    then the whole reply at once. Phase 2 work (real ``--output-format
    stream-json``) can replace this iterator without touching anything else.
    """

    def __init__(self, response: SimpleNamespace) -> None:
        self._response = response
        # ``stream.response`` is read by ``_capture_rate_limits`` — None is
        # explicitly handled there.
        self.response = None

    def __iter__(self) -> Iterator[SimpleNamespace]:
        text = ""
        try:
            text = self._response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError):
            text = ""
        model = getattr(self._response, "model", "claude-cli")

        # Chunk 1: content delta
        yield SimpleNamespace(
            id=getattr(self._response, "id", ""),
            object="chat.completion.chunk",
            model=model,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(
                        role="assistant",
                        content=text,
                        tool_calls=None,
                        reasoning_content=None,
                        reasoning=None,
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        )

        # Chunk 2: finish_reason
        yield SimpleNamespace(
            id=getattr(self._response, "id", ""),
            object="chat.completion.chunk",
            model=model,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        tool_calls=None,
                        reasoning_content=None,
                        reasoning=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=getattr(self._response, "usage", None),
        )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Async-vs-sync caller adapter
# ---------------------------------------------------------------------------


def _run_async(coro) -> Any:
    """Run ``coro`` to completion regardless of caller's loop state.

    Three cases:

    * **No loop running** (the common Hermes case — sync agent loop).
      Just ``asyncio.run``.
    * **Loop running in this thread** (caller is async). Spawning
      ``asyncio.run`` would raise; instead drive the coroutine on a
      throwaway loop in a fresh thread so we don't pollute the
      caller's loop with our subprocess management.
    * **Loop running in a different thread**. Same throwaway-thread
      approach — safest default.

    The throwaway-thread cost is one ``threading.Thread.start()`` per
    call; negligible next to the subprocess spawn.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is None:
        return asyncio.run(coro)

    import threading

    result_box: list[Any] = [None]
    error_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box[0] = asyncio.run(coro)
        except BaseException as exc:  # pragma: no cover — surfaced below
            error_box.append(exc)

    t = threading.Thread(target=_runner, name="hermes-cli-async-bridge", daemon=True)
    t.start()
    t.join()
    if error_box:
        raise error_box[0]
    return result_box[0]


# ---------------------------------------------------------------------------
# JSONL stream parser — claude -p --output-format stream-json
# ---------------------------------------------------------------------------


@dataclass
class _StreamingResult:
    """Aggregated final state of a tools-mode subprocess.

    Populated by :class:`_JsonlStreamIterator` as it consumes events;
    surfaced through the trailing usage chunk so Hermes' streaming
    consumer sees the same shape as a non-streaming completion.
    """

    text: str = ""
    cost_usd: float | None = None
    duration_ms: int | None = None
    session_id: str | None = None
    finish_reason: str = "stop"
    usage: dict[str, Any] | None = None
    is_error: bool = False
    error_message: str | None = None


class _JsonlStreamIterator:
    """Sync OpenAI-shape iterator over an async ``claude -p`` stdout.

    Consumes ``--output-format stream-json`` line-by-line, surfacing:

    * Each *new* assistant text fragment as a content delta chunk.
    * The terminal ``result`` event as a finish_reason+usage chunk.

    Tool-related events (``tool_use`` blocks inside assistant messages,
    ``tool_result`` blocks inside user messages, ``rate_limit_event``,
    ``system`` init/hook events) are intentionally NOT surfaced to
    Hermes — they're internal to claude's own agent loop. Hermes only
    sees the final text the model wrote, which matches the contract
    of a chat-completions provider.

    Lifecycle: caller owns the subprocess. Iterator drives the read
    loop via a private thread + asyncio loop so ``__iter__`` stays
    synchronous (Hermes consumes streams synchronously via ``for``).
    """

    def __init__(
        self,
        *,
        argv: list[str],
        env: dict[str, str],
        prompt: str,
        cwd: str,
        timeout: float,
        model: str,
    ) -> None:
        self._argv = argv
        self._env = env
        self._prompt = prompt
        self._cwd = cwd
        self._timeout = timeout
        self._model = model
        # ``stream.response`` is read by ``_capture_rate_limits`` — None
        # is the documented signal for "no http response object".
        self.response = None
        self._closed = False

    def __iter__(self) -> Iterator[SimpleNamespace]:
        # Run the async pipeline to completion, collecting chunks into a
        # list, then iterate. This trades some peak memory for vastly
        # simpler control flow vs. spinning up a background reader and
        # bridging async-to-sync via a queue. For a tools-mode response
        # the entire output is bounded by claude's own max-turns and
        # max-output-tokens — comfortably within a few MB even for
        # multi-turn sessions.
        chunks = _run_async(self._collect_chunks())
        for chunk in chunks:
            yield chunk

    def close(self) -> None:
        self._closed = True

    async def _collect_chunks(self) -> list[SimpleNamespace]:
        chunks: list[SimpleNamespace] = []
        result = _StreamingResult()
        accumulated_text = ""

        proc = await asyncio.create_subprocess_exec(
            *self._argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._env,
            cwd=self._cwd,
        )

        # Send the prompt as the user message via stdin (claude -p reads
        # the user message there in non-interactive mode).
        try:
            assert proc.stdin is not None
            proc.stdin.write(self._prompt.encode("utf-8"))
            await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            # claude died before we finished writing — stderr will
            # surface the cause when we await proc.wait().
            pass

        async def _read_stdout() -> None:
            nonlocal accumulated_text
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    return
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    # Malformed line — claude shouldn't emit these but
                    # we degrade rather than crash. Log at DEBUG so
                    # production noise stays low.
                    logger.debug("jsonl: skipping malformed line: %r", line[:200])
                    continue
                etype = event.get("type")

                if etype == "system":
                    if event.get("subtype") == "init":
                        result.session_id = event.get("session_id")
                    continue

                if etype == "assistant":
                    msg = event.get("message") or {}
                    for block in msg.get("content") or []:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "text":
                            text = block.get("text") or ""
                            # Some events repeat full content (final
                            # message after a delta stream). Only emit
                            # the *new* suffix to avoid duplication on
                            # the consumer side.
                            if text.startswith(accumulated_text):
                                new_part = text[len(accumulated_text):]
                            elif accumulated_text:
                                # Claude emitted a fresh assistant turn
                                # (post-tool-result reply). Treat the
                                # whole text as new content; consumer
                                # joins on its end.
                                new_part = text
                            else:
                                new_part = text
                            if new_part:
                                accumulated_text += new_part
                                chunks.append(_make_delta_chunk(
                                    text=new_part,
                                    model=self._model,
                                    session_id=result.session_id,
                                ))
                        # tool_use blocks: not surfaced — internal to
                        # claude's loop. Hermes shouldn't see these as
                        # OpenAI-shape ``tool_calls`` because Hermes
                        # didn't initiate them.
                    continue

                if etype == "user":
                    # ``user`` events here echo claude's own tool_result
                    # responses back into the stream. Not surfaced.
                    continue

                if etype == "result":
                    result.text = accumulated_text or str(event.get("result") or "")
                    result.cost_usd = _pick_cost(event)
                    result.duration_ms = event.get("duration_ms")
                    result.is_error = bool(event.get("is_error"))
                    if result.is_error:
                        result.error_message = str(
                            event.get("result") or event
                        )
                        # ``error_max_turns`` → length cap. Otherwise
                        # generic error.
                        if event.get("subtype") == "error_max_turns":
                            result.finish_reason = "length"
                        else:
                            result.finish_reason = "error"
                    result.usage = _build_usage_dict(event)
                    return  # terminal event — nothing useful after

                # Unknown event type: keep going. claude may add new
                # event types in future versions; we shouldn't crash.

        try:
            await asyncio.wait_for(_read_stdout(), timeout=self._timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise ClaudeCliTimeout(int(self._timeout))

        # Drain stderr (keeps the pipe from blocking the child if it
        # writes a lot of warnings). We don't surface stderr to Hermes
        # unless the subprocess exited non-zero.
        stderr_data = b""
        if proc.stderr is not None:
            with contextlib.suppress(Exception):
                stderr_data = await proc.stderr.read()

        rc = await proc.wait()

        if rc != 0:
            raise ClaudeCliFailed(
                returncode=rc,
                stderr=(stderr_data.decode("utf-8", errors="replace")[:500]).strip(),
                stdout_head="",
            )

        # If we never saw a ``result`` event but the process exited 0,
        # surface what we collected with finish_reason=stop. Better than
        # raising and losing the partial output.
        chunks.append(_make_final_chunk(
            model=self._model,
            session_id=result.session_id,
            finish_reason=result.finish_reason,
            usage=result.usage,
        ))
        return chunks


def _make_delta_chunk(
    *, text: str, model: str, session_id: str | None
) -> SimpleNamespace:
    return SimpleNamespace(
        id=session_id or "",
        object="chat.completion.chunk",
        model=model,
        choices=[
            SimpleNamespace(
                index=0,
                delta=SimpleNamespace(
                    role="assistant",
                    content=text,
                    tool_calls=None,
                    reasoning_content=None,
                    reasoning=None,
                ),
                finish_reason=None,
            )
        ],
        usage=None,
    )


def _make_final_chunk(
    *,
    model: str,
    session_id: str | None,
    finish_reason: str,
    usage: dict[str, Any] | None,
) -> SimpleNamespace:
    usage_ns = None
    if usage:
        usage_ns = SimpleNamespace(
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            total_tokens=int(
                (usage.get("input_tokens") or 0)
                + (usage.get("output_tokens") or 0)
            ),
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            total_cost_usd=usage.get("total_cost_usd"),
        )
    return SimpleNamespace(
        id=session_id or "",
        object="chat.completion.chunk",
        model=model,
        choices=[
            SimpleNamespace(
                index=0,
                delta=SimpleNamespace(
                    role=None,
                    content=None,
                    tool_calls=None,
                    reasoning_content=None,
                    reasoning=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage_ns,
    )


def _build_usage_dict(result_event: dict[str, Any]) -> dict[str, Any]:
    usage_blob = result_event.get("usage") or {}
    return {
        "input_tokens": usage_blob.get("input_tokens") or 0,
        "output_tokens": usage_blob.get("output_tokens") or 0,
        "total_cost_usd": _pick_cost(result_event),
    }


# ---------------------------------------------------------------------------
# mcp.json context manager (tools-mode)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _mcp_config_tempdir(
    *, base_url: str, token_env_var: str, session_env_var: str
) -> Iterator[str]:
    """Yield a path to a freshly-written mcp.json. Cleans up on exit.

    The token + session-key go in as ``${VAR}`` placeholders — claude
    substitutes them at MCP-handshake time using the subprocess env
    we pass through ``_subprocess_env(extra=...)``. Secrets never hit
    disk.
    """
    tmpdir = tempfile.mkdtemp(prefix="hermes-cli-mcp-")
    try:
        path = os.path.join(tmpdir, "mcp.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mcpServers": {
                        "hermes": {
                            "type": "http",
                            "url": base_url,
                            "headers": {
                                "Authorization": f"Bearer ${{{token_env_var}}}",
                                "x-session-key": f"${{{session_env_var}}}",
                            },
                        },
                    },
                },
                f,
            )
        yield path
    finally:
        with contextlib.suppress(Exception):
            shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class _ClaudeCliCompletions:
    def __init__(self, client: "ClaudeCliAdapter") -> None:
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        return self._client._create_chat_completion(**kwargs)


class _ClaudeCliChat:
    def __init__(self, client: "ClaudeCliAdapter") -> None:
        self.completions = _ClaudeCliCompletions(client)


class ClaudeCliAdapter:
    """Subprocess-backed Claude Code CLI client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        command: str | None = None,
        workdir: str | None = None,
        timeout: float | int | None = None,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "claude-cli"
        self.base_url = base_url or CLAUDE_CLI_MARKER_BASE_URL
        self._default_headers = dict(default_headers or {})
        self._command = (
            command
            or os.environ.get(CLAUDE_CLI_ENV, "").strip()
            or DEFAULT_CLAUDE_CLI
        )
        self._workdir = workdir or str(Path.home())
        self._timeout = self._normalize_timeout(timeout, DEFAULT_TIMEOUT_SECONDS)
        self.chat = _ClaudeCliChat(self)
        self.is_closed = False

    # --- public surfaces --------------------------------------------------

    def health_check(self) -> tuple[bool, str]:
        """For ``hermes doctor``. Verifies binary is present and responsive."""
        if not shutil.which(self._command):
            return False, f"{self._command} not found on PATH"
        try:
            cp = subprocess.run(
                [self._command, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            return False, "claude --version timed out"
        except FileNotFoundError:
            return False, f"{self._command} not found on PATH"
        if cp.returncode != 0:
            return False, (
                f"`{self._command} --version` exited {cp.returncode}: "
                f"{cp.stderr.strip() or '(no stderr)'}"
            )
        return True, (cp.stdout.strip() or "claude CLI present")

    def close(self) -> None:
        self.is_closed = True

    def complete(self, request: dict[str, Any]) -> dict[str, Any]:
        """Spec-shaped entrypoint: dict in, dict out (OpenAI ChatCompletion)."""
        result = self._run_claude(
            messages=request.get("messages") or [],
            model=request.get("model") or "",
        )
        return _result_to_dict(result, model=request.get("model") or "")

    # --- internal: OpenAI-style facade ------------------------------------

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        timeout: Any = None,
        stream: bool = False,
        **_: Any,
    ) -> Any:
        effective_timeout = self._normalize_timeout(timeout, self._timeout)

        # Tools-mode kicks in only when the caller passed a non-empty
        # tools list AND the loopback bridge is configured (Phase 3
        # patches landed). Otherwise we fall back to the lean
        # no-tools path — preserves backwards compat for tools-less
        # callers and degrades gracefully on a misconfigured plugin.
        if tools and _tools_mode_available():
            return self._create_chat_completion_with_tools(
                model=model or "",
                messages=messages or [],
                stream=stream,
                timeout=effective_timeout,
            )

        result = self._run_claude(
            messages=messages or [],
            model=model or "",
            timeout_override=effective_timeout,
        )
        response = _result_to_namespace(result, model=model or "claude-cli")
        if stream:
            return _FakeStreamIterator(response)
        return response

    def _create_chat_completion_with_tools(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool,
        timeout: float,
    ) -> Any:
        """Tools-mode path: spawn ``claude -p`` as the agentic runner.

        The model gets to see and call ``mcp__hermes__*`` tools via the
        loopback HTTP MCP server. Each call here registers a fresh
        SessionContext so the bridge can route tool dispatches to this
        adapter's owning AIAgent, then spawns the subprocess and streams
        the JSONL result back as OpenAI-shape chunks.
        """
        # Lazy imports — the loopback infra has third-party deps
        # (mcp/uvicorn/starlette) that we don't want to require at
        # plugin-load time.
        try:
            import mcp_loopback  # type: ignore[import-not-found]
            import tool_catalog_bridge  # type: ignore[import-not-found]
        except ImportError:
            from . import mcp_loopback  # type: ignore[no-redef]
            from . import tool_catalog_bridge  # type: ignore[no-redef]

        runtime = mcp_loopback.get_runtime()
        # Idempotent — first tools-mode call wires the bridge, subsequent
        # calls are no-ops.
        tool_catalog_bridge.install_into_runtime(runtime)

        # Resolve the AIAgent reference stashed by Patch 6 at adapter
        # construction time. None means tools-mode is unavailable for
        # this caller (shared/aux client without an agent context); we
        # fall back to the no-tools path to keep the call alive.
        agent_handle = None
        ref = getattr(self, "_hermes_agent_ref", None)
        if callable(ref):
            agent_handle = ref()
        if agent_handle is None:
            logger.warning(
                "tools-mode requested but no AIAgent reference is "
                "available on this adapter — falling back to no-tools "
                "path. (This typically means a shared/aux client was "
                "asked to handle tools; that's not supported.)"
            )
            result = self._run_claude(
                messages=messages,
                model=model,
                timeout_override=timeout,
            )
            response = _result_to_namespace(result, model=model or "claude-cli")
            if stream:
                return _FakeStreamIterator(response)
            return response

        prompt, system = flatten_messages(messages)
        session_key = secrets.token_urlsafe(24)
        session_ctx = mcp_loopback.SessionContext(
            session_key=session_key,
            agent_handle=agent_handle,
            cwd=self._workdir,
        )
        runtime.session_store.register(session_ctx)

        # If the caller wants streaming, return the iterator directly so
        # Hermes consumes chunks as they arrive. For non-streaming, we
        # collect everything into a SimpleNamespace mirroring the lean
        # path's response shape.
        if stream:
            iterator = self._build_streaming_iterator(
                runtime=runtime,
                session_key=session_key,
                model=model,
                system=system,
                prompt=prompt,
                timeout=timeout,
            )
            # Drop the session when iteration completes. Wrap iterator's
            # close to do the cleanup; Hermes calls ``stream.close()``
            # on completion.
            iterator = _SessionGuardedIterator(
                inner=iterator,
                on_close=lambda: runtime.session_store.drop(session_key),
            )
            return iterator

        # Non-streaming: drive the iterator to completion and re-shape
        # into the SimpleNamespace surface that Hermes expects when
        # stream=False.
        try:
            chunks = list(self._build_streaming_iterator(
                runtime=runtime,
                session_key=session_key,
                model=model,
                system=system,
                prompt=prompt,
                timeout=timeout,
            ))
        finally:
            runtime.session_store.drop(session_key)

        return _chunks_to_namespace(chunks, model=model or "claude-cli")

    def _build_streaming_iterator(
        self,
        *,
        runtime: Any,
        session_key: str,
        model: str,
        system: str,
        prompt: str,
        timeout: float,
    ) -> "_JsonlStreamIterator":
        """Construct the JSONL iterator with mcp.json + env injection."""
        # The mcp.json tempdir lifetime must outlive the iterator's
        # __iter__ call (claude reads the file on subprocess startup).
        # We can't use a regular `with` here because the iterator is
        # returned to the caller; instead we delegate cleanup to the
        # iterator's close() via a guard wrapper. For simplicity we
        # embed the mcp.json directly as a CLI argument that points
        # to the file, and clean up after iteration via the guard.
        tmpdir = tempfile.mkdtemp(prefix="hermes-cli-mcp-")
        cfg_path = os.path.join(tmpdir, "mcp.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mcpServers": {
                        "hermes": {
                            "type": "http",
                            "url": runtime.base_url,
                            "headers": {
                                "Authorization": "Bearer ${HERMES_MCP_TOKEN}",
                                "x-session-key": "${HERMES_MCP_SESSION_KEY}",
                            },
                        },
                    },
                },
                f,
            )

        argv = self._build_argv_with_tools(
            model=model,
            system=system,
            mcp_config_path=cfg_path,
        )
        env = self._subprocess_env(extra={
            "HERMES_MCP_TOKEN": runtime.owner_token,
            "HERMES_MCP_SESSION_KEY": session_key,
        })

        iterator = _JsonlStreamIterator(
            argv=argv,
            env=env,
            prompt=prompt,
            cwd=self._workdir,
            timeout=timeout,
            model=model or "claude-cli",
        )

        # Wrap close() to clean up the tempdir after iteration.
        original_close = iterator.close

        def _close_with_cleanup() -> None:
            try:
                original_close()
            finally:
                with contextlib.suppress(Exception):
                    shutil.rmtree(tmpdir, ignore_errors=True)

        iterator.close = _close_with_cleanup  # type: ignore[method-assign]
        return iterator

    # --- core subprocess invocation ---------------------------------------

    def _run_claude(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str,
        timeout_override: float | None = None,
    ) -> ClaudeCliResult:
        prompt, system = flatten_messages(messages)
        argv = self._build_argv(model=model, system=system)
        timeout = timeout_override if timeout_override is not None else self._timeout

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "claude-cli spawn: argv=%s cwd=%s prompt_bytes=%d system_bytes=%d",
                argv, self._workdir, len(prompt.encode("utf-8")), len(system.encode("utf-8")),
            )

        started = time.monotonic()
        try:
            cp = subprocess.run(
                argv,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self._workdir,
                env=self._subprocess_env(),
            )
        except FileNotFoundError as exc:
            raise ClaudeCliNotInstalled(self._command) from exc
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCliTimeout(int(timeout)) from exc

        elapsed_ms = int((time.monotonic() - started) * 1000)

        if cp.returncode != 0:
            raise ClaudeCliFailed(
                returncode=cp.returncode,
                stderr=(cp.stderr or "").strip(),
                stdout_head=(cp.stdout or "")[:500],
            )

        try:
            parsed = json.loads(cp.stdout or "")
        except json.JSONDecodeError as exc:
            raise ClaudeCliFailed(
                returncode=0,
                stderr=f"non-JSON output from claude: {exc}",
                stdout_head=(cp.stdout or "")[:500],
            ) from exc

        result_event = _extract_result_event(parsed)
        if result_event is None:
            raise ClaudeCliFailed(
                returncode=0,
                stderr="no result event in claude output",
                stdout_head=(cp.stdout or "")[:500],
            )

        if result_event.get("is_error"):
            raise ClaudeCliFailed(
                returncode=0,
                stderr=str(result_event.get("result") or result_event),
                stdout_head=(cp.stdout or "")[:500],
            )

        text = str(result_event.get("result") or "")
        return ClaudeCliResult(
            text=text,
            cost_usd=_pick_cost(result_event),
            duration_ms=result_event.get("duration_ms") or elapsed_ms,
            session_id=result_event.get("session_id"),
            raw=result_event,
        )

    # --- helpers ----------------------------------------------------------

    def _build_argv(self, *, model: str, system: str) -> list[str]:
        """Backwards-compatible alias for :meth:`_build_argv_no_tools`.

        Kept so `tests/test_adapter.py::test_argv_includes_lean_mode_flags`
        and any external imports keep working unchanged.
        """
        return self._build_argv_no_tools(model=model, system=system)

    def _build_argv_no_tools(self, *, model: str, system: str) -> list[str]:
        """Lean mode argv — what we shipped before tools-mode existed.

        Stock `claude -p` loads MCP servers, skills, agents, plugins,
        slash-commands — ~60k tokens of system prompt and ~3s startup
        overhead. This branch strips all of that.
        """
        argv: list[str] = [self._command, "-p"]
        if model:
            argv += ["--model", model]
        argv += [
            "--output-format", "json",
            "--max-turns", "1",
            "--disallowed-tools", "*",
            "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}',
            "--setting-sources", "",
            "--disable-slash-commands",
            "--tools", "",
            "--no-session-persistence",
        ]
        # Replace (not append) the system prompt: Hermes treats
        # claude-cli as a chat-completions provider, so the agentic
        # default prompt only inflates context and pollutes responses.
        argv += ["--system-prompt", system or "You are a helpful AI assistant."]
        return argv

    def _build_argv_with_tools(
        self,
        *,
        model: str,
        system: str,
        mcp_config_path: str,
    ) -> list[str]:
        """Agentic mode argv — claude -p as the tool-calling runner.

        ``--setting-sources user`` is required so claude reads
        ``~/.claude/.credentials.json`` for subscription auth. We do
        NOT pass ``--disable-slash-commands`` here because a future
        Hermes tool may shell into a claude slash command; if cost
        becomes an issue, this is the first knob to revisit.

        Note: ``--allowedTools "mcp__hermes__*"`` is a glob — only our
        loopback's tools are visible to the model. Claude's own
        internal tools (``ToolSearch``, ``Bash``, etc.) are off-limits
        for the model, but claude itself may invoke its internal
        ToolSearch as part of its agentic loop (that's fine — those
        calls don't reach our loopback and don't affect Hermes).
        """
        argv: list[str] = [self._command, "-p"]
        if model:
            argv += ["--model", model]
        argv += [
            "--output-format", "stream-json",
            "--verbose",
            # Ensures claude reads ~/.claude/.credentials.json. Setting
            # to "" or "project" would break subscription auth or let
            # users surprise the gateway with project-level MCP servers.
            "--setting-sources", "user",
            "--allowedTools", "mcp__hermes__*",
            "--strict-mcp-config",
            "--mcp-config", mcp_config_path,
        ]
        # Custom system prompt only when Hermes supplied one — otherwise
        # claude's own agentic prompt is the right baseline (the model
        # needs context about its tool-calling surface).
        if system:
            argv += ["--append-system-prompt", system]
        return argv

    def _subprocess_env(
        self, *, extra: dict[str, str] | None = None
    ) -> dict[str, str]:
        """Build the subprocess env: parent env minus the scrub list, plus extras.

        ``extra`` lets the tools-mode branch inject ``HERMES_MCP_TOKEN``
        and ``HERMES_MCP_SESSION_KEY``; claude reads those at MCP
        handshake time via the ``${VAR}`` substitution in mcp.json so
        secrets never hit disk.
        """
        env = os.environ.copy()
        for key in _CLAUDE_CLI_CLEAR_ENV:
            env.pop(key, None)
        env["HOME"] = os.environ.get("HOME", str(Path.home()))
        if extra:
            env.update(extra)
        return env

    @staticmethod
    def _normalize_timeout(value: Any, default: float | int) -> float:
        if value is None:
            return float(default)
        if isinstance(value, (int, float)):
            return float(value)
        candidates = [
            getattr(value, attr, None)
            for attr in ("read", "write", "connect", "pool", "timeout")
        ]
        numeric = [float(v) for v in candidates if isinstance(v, (int, float))]
        return max(numeric) if numeric else float(default)


# ---------------------------------------------------------------------------
# Tools-mode helpers
# ---------------------------------------------------------------------------


_tools_mode_warned = False


def _tools_mode_available() -> bool:
    """Probe whether the loopback bridge is wired up.

    Cheap predicate run on every ``_create_chat_completion(tools=...)``
    call. Returns False if:

    * ``mcp``/``uvicorn``/``starlette`` aren't installed (loopback
      module raises ``McpLoopbackUnavailable`` when imported lazily).
    * ``apply_patches`` didn't get to ``_patch_expose_tool_bridge``
      yet (e.g. circular-import gotcha during test bootstrap).
    * The bridge module's own dependencies (e.g. ``mcp_loopback``) fail
      to import — common cause: absolute-vs-relative import mismatch
      between test and Hermes-package contexts.

    The negative case falls through to the no-tools path with a one-time
    WARN so the user can see WHY their tools aren't being called.
    """
    global _tools_mode_warned

    # Try both relative and absolute — see tool_catalog_bridge.py for
    # why this dual-import dance exists.
    try:
        from . import tool_catalog_bridge  # type: ignore[import-not-found]
    except ImportError:
        try:
            import tool_catalog_bridge  # type: ignore[no-redef]
        except ImportError as exc:
            if not _tools_mode_warned:
                logger.warning(
                    "tools-mode unavailable: tool_catalog_bridge import "
                    "failed (%s). Hermes will fall back to text-only "
                    "responses; the model will describe tools as XML "
                    "instead of calling them. Reinstall plugin deps: "
                    "`pip install -e <plugin-dir>`.",
                    exc,
                )
                _tools_mode_warned = True
            return False

    if not tool_catalog_bridge.get_bridge().is_configured():
        if not _tools_mode_warned:
            logger.warning(
                "tools-mode unavailable: bridge not configured (Patch "
                "G/H didn't land — check `apply_patches()` logs). "
                "Hermes will fall back to text-only responses; the "
                "model will describe tools as XML instead of calling them."
            )
            _tools_mode_warned = True
        return False

    return True


class _SessionGuardedIterator:
    """Wrap a streaming iterator so a cleanup hook fires on close().

    Hermes calls ``stream.close()`` on terminal events. We use that to
    drop the SessionContext (and any tempdir attached to the inner
    iterator).
    """

    def __init__(self, *, inner: Any, on_close) -> None:
        self._inner = inner
        self._on_close = on_close
        # ``stream.response`` is read by ``_capture_rate_limits``.
        self.response = getattr(inner, "response", None)

    def __iter__(self):
        try:
            yield from self._inner
        finally:
            self.close()

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            try:
                self._on_close()
            except Exception as exc:  # pragma: no cover — defensive
                logger.debug("session guard cleanup raised: %s", exc)


def _chunks_to_namespace(
    chunks: list[SimpleNamespace], *, model: str
) -> SimpleNamespace:
    """Collapse a stream of chunks into a non-streaming response shape.

    Mirrors :func:`_result_to_namespace` so the tools-mode and lean
    paths produce identical surfaces when ``stream=False``. Concatenates
    delta content, propagates the final usage chunk's tokens/cost.
    """
    text_parts: list[str] = []
    usage = None
    finish_reason = "stop"
    session_id = ""
    for chunk in chunks:
        for choice in getattr(chunk, "choices", []) or []:
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None) if delta else None
            if isinstance(content, str) and content:
                text_parts.append(content)
            fr = getattr(choice, "finish_reason", None)
            if fr:
                finish_reason = fr
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        if not session_id and getattr(chunk, "id", ""):
            session_id = chunk.id

    text = "".join(text_parts)
    if usage is None:
        usage = SimpleNamespace(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            total_cost_usd=None,
        )
    message = SimpleNamespace(
        role="assistant",
        content=text,
        tool_calls=[],
        reasoning=None,
        reasoning_content=None,
        reasoning_details=None,
    )
    choice = SimpleNamespace(
        index=0,
        message=message,
        finish_reason=finish_reason,
    )
    return SimpleNamespace(
        id=session_id or f"claude-cli-{int(time.time())}",
        object="chat.completion",
        model=model,
        created=int(time.time()),
        choices=[choice],
        usage=usage,
        claude_cli_raw={},
    )


# ---------------------------------------------------------------------------
# Output shaping
# ---------------------------------------------------------------------------


def _extract_result_event(parsed: Any) -> dict[str, Any] | None:
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        for item in reversed(parsed):
            if isinstance(item, dict) and item.get("type") == "result":
                return item
        for item in reversed(parsed):
            if isinstance(item, dict):
                return item
    return None


def _pick_cost(payload: dict[str, Any]) -> float | None:
    for key in ("total_cost_usd", "cost_usd"):
        value = payload.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _result_to_dict(result: ClaudeCliResult, *, model: str) -> dict[str, Any]:
    return {
        "id": result.session_id or f"claude-cli-{int(time.time())}",
        "object": "chat.completion",
        "model": model or "claude-cli",
        "created": int(time.time()),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "total_cost_usd": result.cost_usd,
            "duration_ms": result.duration_ms,
            "duration_api_ms": result.raw.get("duration_api_ms"),
            "num_turns": result.raw.get("num_turns"),
            "input_tokens": (result.raw.get("usage") or {}).get("input_tokens"),
            "output_tokens": (result.raw.get("usage") or {}).get("output_tokens"),
        },
        "claude_cli_raw": result.raw,
    }


def _result_to_namespace(result: ClaudeCliResult, *, model: str) -> SimpleNamespace:
    usage_blob = result.raw.get("usage") or {}
    usage = SimpleNamespace(
        prompt_tokens=int(usage_blob.get("input_tokens") or 0),
        completion_tokens=int(usage_blob.get("output_tokens") or 0),
        total_tokens=int(
            (usage_blob.get("input_tokens") or 0)
            + (usage_blob.get("output_tokens") or 0)
        ),
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        total_cost_usd=result.cost_usd,
    )
    message = SimpleNamespace(
        role="assistant",
        content=result.text,
        tool_calls=[],
        reasoning=None,
        reasoning_content=None,
        reasoning_details=None,
    )
    choice = SimpleNamespace(
        index=0,
        message=message,
        finish_reason="stop",
    )
    return SimpleNamespace(
        id=result.session_id or f"claude-cli-{int(time.time())}",
        object="chat.completion",
        model=model or "claude-cli",
        created=int(time.time()),
        choices=[choice],
        usage=usage,
        claude_cli_raw=result.raw,
    )
