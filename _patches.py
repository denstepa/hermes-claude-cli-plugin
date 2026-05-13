"""Monkey-patch helpers wiring claude-cli into Hermes core.

The plugin :func:`apply_patches` calls each ``_patch_*`` helper in turn.
Each helper:

* imports the upstream symbol it targets;
* wraps it (or mutates it for dicts) so claude-cli is handled;
* delegates to the original implementation for any non-claude-cli case;
* is idempotent (re-imports skip work via a ``_claude_cli_patched`` flag);
* logs a clear warning and returns if the target was renamed/removed
  upstream — partial functionality beats a crash, and the warning tells
  the user what to fix.

Why patches at all rather than core edits:

  Hermes' user-plugin discovery (``providers/__init__.py::_discover_providers``)
  imports each plugin's ``__init__.py`` lazily on the first
  ``get_provider_profile()`` call. By that point hermes core is loaded and
  every dispatch function exists as an importable symbol. Mutating those
  symbols there lands the claude-cli branches before any agent dispatch
  runs (verified: agent client creation happens after profile resolution).
"""

from __future__ import annotations

import logging
import os
import shutil
import weakref
from typing import Any

try:
    # Hermes' plugin discovery loads us as a real package, so relative
    # imports resolve to ``<plugin>/adapter.py`` directly.
    from .adapter import (
        CLAUDE_CLI_ENV,
        CLAUDE_CLI_MARKER_BASE_URL,
        DEFAULT_CLAUDE_CLI,
        ClaudeCliAdapter,
    )
except ImportError:
    # Pytest with ``--import-mode=importlib`` and ``--confcutdir=tests``
    # imports each module as a top-level name; tests/conftest.py prepends
    # the plugin dir to ``sys.path`` so ``adapter`` resolves there.
    from adapter import (  # type: ignore[no-redef]
        CLAUDE_CLI_ENV,
        CLAUDE_CLI_MARKER_BASE_URL,
        DEFAULT_CLAUDE_CLI,
        ClaudeCliAdapter,
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patch 1: HERMES_OVERLAYS dict
# ---------------------------------------------------------------------------


def _patch_overlays() -> None:
    try:
        from hermes_cli import providers as _pmod
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("claude-cli plugin: cannot patch HERMES_OVERLAYS: %s", exc)
        return

    overlays = getattr(_pmod, "HERMES_OVERLAYS", None)
    HermesOverlay = getattr(_pmod, "HermesOverlay", None)
    if overlays is None or HermesOverlay is None:
        logger.warning(
            "claude-cli plugin: HERMES_OVERLAYS or HermesOverlay missing on "
            "hermes_cli.providers — skipping overlay registration"
        )
        return

    if "claude-cli" in overlays:
        return  # already registered (idempotent)

    overlays["claude-cli"] = HermesOverlay(
        transport="openai_chat",
        auth_type="external_process",
        base_url_override=CLAUDE_CLI_MARKER_BASE_URL,
        extra_env_vars=(CLAUDE_CLI_ENV,),
    )


# ---------------------------------------------------------------------------
# Patch 2: PROVIDER_REGISTRY dict
# ---------------------------------------------------------------------------


def _patch_provider_registry() -> None:
    try:
        from hermes_cli import auth as _amod
    except Exception as exc:
        logger.warning("claude-cli plugin: cannot patch PROVIDER_REGISTRY: %s", exc)
        return

    registry = getattr(_amod, "PROVIDER_REGISTRY", None)
    ProviderConfig = getattr(_amod, "ProviderConfig", None)
    if registry is None or ProviderConfig is None:
        logger.warning(
            "claude-cli plugin: PROVIDER_REGISTRY or ProviderConfig missing on "
            "hermes_cli.auth — skipping registry registration"
        )
        return

    if "claude-cli" in registry:
        return

    registry["claude-cli"] = ProviderConfig(
        id="claude-cli",
        name="Claude Code CLI",
        auth_type="external_process",
        inference_base_url=CLAUDE_CLI_MARKER_BASE_URL,
    )


# ---------------------------------------------------------------------------
# Patch 3: resolve_external_process_provider_credentials
# ---------------------------------------------------------------------------


def _resolve_claude_cli_creds() -> dict[str, Any]:
    """Build the credentials dict for the claude-cli provider.

    Mirrors the soft-fork's branch in ``hermes_cli.auth``: locate the
    binary on PATH (or via ``HERMES_CLAUDE_CLI_COMMAND``), raise a clear
    AuthError when missing so users see install instructions.
    """
    from hermes_cli.auth import AuthError

    command = os.getenv(CLAUDE_CLI_ENV, "").strip() or DEFAULT_CLAUDE_CLI
    resolved_command = shutil.which(command) if command else None
    if not resolved_command:
        raise AuthError(
            f"Could not find the Claude Code CLI command '{command}'. "
            "Install Claude Code (`npm install -g @anthropic-ai/claude-code`) "
            "and run `claude` once to log in, or set HERMES_CLAUDE_CLI_COMMAND.",
            provider="claude-cli",
            code="missing_claude_cli",
        )

    return {
        "provider": "claude-cli",
        "api_key": "claude-cli",
        "base_url": CLAUDE_CLI_MARKER_BASE_URL,
        "command": resolved_command or command,
        "args": [],
        "source": "process",
    }


def _patch_resolve_external_process_creds() -> None:
    try:
        from hermes_cli import auth as _amod
    except Exception as exc:
        logger.warning(
            "claude-cli plugin: cannot patch resolve_external_process_provider_credentials: %s",
            exc,
        )
        return

    original = getattr(_amod, "resolve_external_process_provider_credentials", None)
    if original is None:
        logger.warning(
            "claude-cli plugin: resolve_external_process_provider_credentials "
            "missing on hermes_cli.auth — skipping wrap"
        )
        return

    if getattr(original, "_claude_cli_patched", False):
        return

    def patched(provider_id: str) -> dict[str, Any]:
        if provider_id == "claude-cli":
            return _resolve_claude_cli_creds()
        return original(provider_id)

    patched._claude_cli_patched = True  # type: ignore[attr-defined]
    _amod.resolve_external_process_provider_credentials = patched


# ---------------------------------------------------------------------------
# Patch 4: resolve_runtime_provider
# ---------------------------------------------------------------------------


_CLAUDE_CLI_ALIASES = {"claude-cli", "claude-code-cli", "claude-subprocess"}


def _patch_resolve_runtime_provider() -> None:
    try:
        from hermes_cli import runtime_provider as _rmod
    except Exception as exc:
        logger.warning("claude-cli plugin: cannot patch resolve_runtime_provider: %s", exc)
        return

    original = getattr(_rmod, "resolve_runtime_provider", None)
    resolve_requested_provider = getattr(_rmod, "resolve_requested_provider", None)
    if original is None or resolve_requested_provider is None:
        logger.warning(
            "claude-cli plugin: resolve_runtime_provider or resolve_requested_provider "
            "missing on hermes_cli.runtime_provider — skipping wrap"
        )
        return

    if getattr(original, "_claude_cli_patched", False):
        return

    def patched(requested: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            rp = resolve_requested_provider(requested)
        except Exception:
            rp = None

        if isinstance(rp, str) and rp.strip().lower() in _CLAUDE_CLI_ALIASES:
            # Retry the AIAgent._create_openai_client patch in case it
            # failed at apply_patches() time (e.g. plugin discovery fired
            # while run_agent was still partially initialised). By the
            # time runtime resolution is requested, run_agent has finished
            # importing and AIAgent is defined.
            _retry_create_openai_client_patch()
            try:
                creds = _resolve_claude_cli_creds()
            except Exception:
                # AuthError → bubble up the same way the original would for
                # any explicit provider that fails credential resolution.
                raise
            return {
                "provider": "claude-cli",
                # chat_completions routes through ``_create_openai_client``,
                # where the claude-cli dispatch branch swaps in
                # ClaudeCliAdapter instead of an HTTP-backed OpenAI client.
                "api_mode": "chat_completions",
                "base_url": creds.get("base_url") or CLAUDE_CLI_MARKER_BASE_URL,
                "api_key": creds.get("api_key", "claude-cli"),
                "command": creds.get("command", ""),
                "args": list(creds.get("args") or []),
                "source": creds.get("source", "process"),
                "requested_provider": requested,
            }
        # Upstream ``resolve_runtime_provider`` is declared keyword-only
        # (``def resolve_runtime_provider(*, requested=None, ...)``).
        # Forwarding ``requested`` positionally raises TypeError, which the
        # gateway surfaces as "Provider authentication failed" for every
        # non-claude-cli call.
        return original(requested=requested, **kwargs)

    patched._claude_cli_patched = True  # type: ignore[attr-defined]
    _rmod.resolve_runtime_provider = patched


# ---------------------------------------------------------------------------
# Patch 5: agent.auxiliary_client.resolve_provider_client
# ---------------------------------------------------------------------------


def _patch_auxiliary_resolve_provider_client() -> None:
    try:
        from agent import auxiliary_client as _ac
    except Exception as exc:
        logger.warning(
            "claude-cli plugin: cannot patch auxiliary_client.resolve_provider_client: %s",
            exc,
        )
        return

    original = getattr(_ac, "resolve_provider_client", None)
    if original is None:
        logger.warning(
            "claude-cli plugin: resolve_provider_client missing on "
            "agent.auxiliary_client — skipping wrap"
        )
        return

    if getattr(original, "_claude_cli_patched", False):
        return

    def patched(provider: str, *args: Any, **kwargs: Any):
        if provider != "claude-cli":
            return original(provider, *args, **kwargs)

        # Mirror the soft-fork branch: build a ClaudeCliAdapter from
        # external-process credentials, fall back to the profile's
        # default_aux_model when the caller didn't pass one (cheap aux
        # tasks like title generation, context compression).
        try:
            from hermes_cli.auth import resolve_external_process_provider_credentials
            creds = resolve_external_process_provider_credentials("claude-cli")
        except Exception as exc:
            logger.warning("claude-cli plugin: aux creds resolution failed: %s", exc)
            return None, None

        # ``resolve_provider_client(provider, model="", *, ..., main_runtime,
        # async_mode, is_vision, ...)``. Pull what we need defensively.
        model = ""
        if args:
            model = str(args[0] or "")
        else:
            model = str(kwargs.get("model") or "")
        main_runtime = kwargs.get("main_runtime") or {}
        async_mode = bool(kwargs.get("async_mode"))
        is_vision = bool(kwargs.get("is_vision"))

        final_model = model or (main_runtime.get("model") if isinstance(main_runtime, dict) else "")
        if not final_model:
            try:
                from providers import get_provider_profile
                _prof = get_provider_profile("claude-cli")
                final_model = (getattr(_prof, "default_aux_model", "") or "") if _prof else ""
            except Exception:
                final_model = ""
            final_model = final_model or "claude-haiku-4-5"

        api_key = str(creds.get("api_key", "")).strip() or "claude-cli"
        base_url = str(creds.get("base_url", "")).strip() or CLAUDE_CLI_MARKER_BASE_URL
        command = str(creds.get("command", "")).strip() or None
        client = ClaudeCliAdapter(
            api_key=api_key,
            base_url=base_url,
            command=command,
        )

        if async_mode:
            try:
                _to_async = getattr(_ac, "_to_async_client", None)
                if _to_async is not None:
                    return _to_async(client, final_model, is_vision=is_vision)
            except Exception as exc:
                logger.warning(
                    "claude-cli plugin: _to_async_client wrap failed (%s); "
                    "returning sync client", exc,
                )
        return client, final_model

    patched._claude_cli_patched = True  # type: ignore[attr-defined]
    _ac.resolve_provider_client = patched


# ---------------------------------------------------------------------------
# Patch 6: AIAgent._create_openai_client
# ---------------------------------------------------------------------------


_OPENAI_CLIENT_KWARG_KEYS = {"api_key", "base_url", "default_headers", "timeout"}


def _retry_create_openai_client_patch() -> None:
    """Retry the AIAgent patch from inside the runtime-resolution wrapper.

    Why: hermes' plugin discovery can fire DURING run_agent's own import
    when a module-level call hits ``get_provider_profile()``. At that point
    ``AIAgent`` doesn't yet exist on the partially-initialised run_agent
    module, and the initial patch attempt is silently skipped with a
    logged warning. By the time anyone calls ``resolve_runtime_provider()``
    run_agent has finished importing, so retrying here lands the patch
    before any client is actually created.
    """
    try:
        from run_agent import AIAgent
    except Exception:
        return
    if getattr(getattr(AIAgent, "_create_openai_client", None), "_claude_cli_patched", False):
        return
    _patch_create_openai_client()


def _patch_create_openai_client() -> None:
    try:
        from run_agent import AIAgent
    except Exception as exc:
        logger.warning(
            "claude-cli plugin: cannot patch AIAgent._create_openai_client: %s", exc
        )
        return

    original = getattr(AIAgent, "_create_openai_client", None)
    if original is None:
        logger.warning(
            "claude-cli plugin: AIAgent._create_openai_client missing — skipping wrap"
        )
        return

    if getattr(original, "_claude_cli_patched", False):
        return

    def patched(self, client_kwargs: dict, *, reason: str, shared: bool):
        base_url = str(client_kwargs.get("base_url") or "")
        if (
            getattr(self, "provider", None) == "claude-cli"
            or base_url.startswith(CLAUDE_CLI_MARKER_BASE_URL)
        ):
            safe_kwargs = {
                k: v for k, v in client_kwargs.items() if k in _OPENAI_CLIENT_KWARG_KEYS
            }
            client = ClaudeCliAdapter(**safe_kwargs)
            # Stash a weak reference to the AIAgent. The adapter's
            # tools-mode (Phase 4) reads it to populate
            # SessionContext.agent_handle so the loopback bridge can
            # dispatch tool calls back into the right agent.
            #
            # Why weakref: avoid creating a refcycle with the AIAgent
            # (agent → client → agent) that would prevent natural GC.
            # If shared=True, the adapter may outlive the agent that
            # created it; the bridge handles a dead weakref by skipping
            # tools-mode and falling back to text-only output.
            try:
                client._hermes_agent_ref = weakref.ref(self)  # type: ignore[attr-defined]
            except TypeError:
                # Some test stubs aren't weakref-able (e.g. plain objects
                # constructed via SimpleNamespace). Degrade silently —
                # tools-mode will simply detect the missing ref and skip.
                client._hermes_agent_ref = None  # type: ignore[attr-defined]
            try:
                _ctx = self._client_log_context()
            except Exception:
                _ctx = ""
            logger.info(
                "Claude Code CLI adapter created (%s, shared=%s) %s",
                reason,
                shared,
                _ctx,
            )
            return client
        return original(self, client_kwargs, reason=reason, shared=shared)

    patched._claude_cli_patched = True  # type: ignore[attr-defined]
    AIAgent._create_openai_client = patched  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Patch G: expose Hermes' tool catalog to the loopback bridge.
# Patch H: expose Hermes' tool executor to the loopback bridge.
#
# Both are implemented as a single ``configure(...)`` call on the bridge
# singleton, with closures that resolve the right AIAgent via the
# SessionContext attached to each MCP request. The bridge module's own
# ``is_configured()`` flag serves as the "patch landed" marker.
#
# Lazy import: ``tool_catalog_bridge`` imports ``mcp_loopback``, which
# pulls in ``mcp`` / ``starlette`` / ``uvicorn``. We don't want plugin
# load to fail when those are missing; the bridge only matters when an
# adapter call actually requests tools, so we defer the import until
# this patch fires (which is safe because apply_patches is idempotent
# and degrades gracefully if the import errors).
# ---------------------------------------------------------------------------


def _hermes_catalog_provider(session: Any) -> list[dict[str, Any]]:
    """Return the Hermes-side OpenAI-format tool list for ``session``.

    Resolution order:
      1. ``session.agent_handle`` (set by the adapter when it registers
         the per-call SessionContext). This is the live AIAgent's
         filtered toolset — what the model should actually see.
      2. Empty list if the session is missing or its agent has been
         garbage-collected (weakref dead). The MCP server will return
         an empty ``tools/list`` and the model will refuse to call
         anything; that's the correct degraded behavior, not a crash.
    """
    if session is None:
        return []
    agent = getattr(session, "agent_handle", None)
    if agent is None:
        return []
    tools = getattr(agent, "tools", None)
    if not isinstance(tools, list):
        return []
    return list(tools)


def _hermes_tool_executor(name: str, args: dict[str, Any], session: Any) -> str:
    """Dispatch ``name`` into ``session``'s AIAgent via ``_invoke_tool``.

    Why pass ``pre_tool_block_checked=True``: Hermes' plugin-pre-call
    block hook fires inside ``_invoke_tool`` itself when this flag is
    False. Tools dispatched through the loopback have already passed the
    MCP server's allow-list (``mcp__hermes__*``); re-firing the block
    hook would double-fire it for plugins that count invocations.

    Why an empty ``messages`` list: ``_invoke_tool`` only consults
    messages for tools that mutate the conversation transcript
    (``write_file``, ``patch``, etc.). The agentic loop happens inside
    ``claude -p``, not Hermes, so passing the live transcript is wrong.
    Tools that need transcript context will receive an empty one —
    which is the same as how a fresh subagent would see them.
    """
    if session is None:
        raise RuntimeError(
            "tool dispatch attempted without a session context — "
            "loopback session_key may have expired or auth middleware "
            "didn't stamp the request"
        )
    agent = getattr(session, "agent_handle", None)
    if agent is None:
        raise RuntimeError(
            "tool dispatch attempted but the AIAgent reference is "
            "unavailable (likely garbage-collected after the adapter "
            "spawned the subprocess)"
        )
    invoke = getattr(agent, "_invoke_tool", None)
    if invoke is None:
        raise RuntimeError(
            "AIAgent._invoke_tool not present — upstream Hermes API "
            "may have changed"
        )
    return invoke(
        name,
        args,
        "",  # effective_task_id — unused for most tools
        None,  # tool_call_id — claude-side; not threaded through MCP
        messages=[],
        pre_tool_block_checked=True,
    )


def _patch_expose_tool_bridge() -> None:
    """Install the Hermes-backed catalog + executor into the bridge.

    Idempotent via the bridge's own ``is_configured()`` flag. If the
    bridge module fails to import (missing ``mcp`` SDK), log once at
    INFO and skip — adapter falls back to its tools-less path with a
    one-time WARN when a caller asks for tools.
    """
    try:
        from . import tool_catalog_bridge as _tcb
    except ImportError:
        try:
            import tool_catalog_bridge as _tcb  # type: ignore[no-redef]
        except ImportError as exc:
            # WARNING (not INFO) because this is a real degradation:
            # the user wired up tools-mode but it won't activate, and
            # without this surfaced they'd just see XML-shaped tool calls
            # leak into chat. Common causes: missing mcp/uvicorn/starlette
            # deps, or absolute-vs-relative import mismatch in the bridge
            # module's own imports.
            logger.warning(
                "claude-cli plugin: tool_catalog_bridge unavailable (%s) — "
                "tools-mode will degrade to text-only. Install plugin "
                "deps with `pip install -e <plugin-dir>` or check the "
                "import path.",
                exc,
            )
            return

    bridge = _tcb.get_bridge()
    if bridge.is_configured():
        return
    bridge.configure(
        catalog_provider=_hermes_catalog_provider,
        executor=_hermes_tool_executor,
    )


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def apply_patches() -> None:
    """Apply all monkey-patches. Safe to call multiple times."""
    _patch_overlays()
    _patch_provider_registry()
    _patch_resolve_external_process_creds()
    _patch_resolve_runtime_provider()
    _patch_auxiliary_resolve_provider_client()
    _patch_create_openai_client()
    _patch_expose_tool_bridge()


def patch_targets_landed() -> dict[str, bool]:
    """Diagnostic: return which patches successfully attached.

    Used by tests and ``hermes doctor``-style integrations to detect
    upstream renames before users hit cryptic dispatch failures.
    """
    landed: dict[str, bool] = {}

    try:
        from hermes_cli import providers as _pmod
        landed["overlays"] = "claude-cli" in getattr(_pmod, "HERMES_OVERLAYS", {})
    except Exception:
        landed["overlays"] = False

    try:
        from hermes_cli import auth as _amod
        landed["provider_registry"] = "claude-cli" in getattr(_amod, "PROVIDER_REGISTRY", {})
        landed["resolve_external_process_creds"] = bool(
            getattr(getattr(_amod, "resolve_external_process_provider_credentials", None),
                    "_claude_cli_patched", False)
        )
    except Exception:
        landed["provider_registry"] = False
        landed["resolve_external_process_creds"] = False

    try:
        from hermes_cli import runtime_provider as _rmod
        landed["resolve_runtime_provider"] = bool(
            getattr(getattr(_rmod, "resolve_runtime_provider", None),
                    "_claude_cli_patched", False)
        )
    except Exception:
        landed["resolve_runtime_provider"] = False

    try:
        from agent import auxiliary_client as _ac
        landed["auxiliary_resolve_provider_client"] = bool(
            getattr(getattr(_ac, "resolve_provider_client", None),
                    "_claude_cli_patched", False)
        )
    except Exception:
        landed["auxiliary_resolve_provider_client"] = False

    try:
        from run_agent import AIAgent
        landed["create_openai_client"] = bool(
            getattr(getattr(AIAgent, "_create_openai_client", None),
                    "_claude_cli_patched", False)
        )
    except Exception:
        landed["create_openai_client"] = False

    # Patch G/H — bridge configuration. The bridge is a separate module
    # that may not have been imported yet (lazy on first tools-mode call).
    # If import fails, the patch is considered not landed.
    try:
        try:
            from . import tool_catalog_bridge as _tcb
        except ImportError:
            import tool_catalog_bridge as _tcb  # type: ignore[no-redef]
        landed["tool_bridge_configured"] = bool(_tcb.get_bridge().is_configured())
    except Exception:
        landed["tool_bridge_configured"] = False

    return landed
