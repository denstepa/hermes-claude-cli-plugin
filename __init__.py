"""Claude Code CLI provider plugin.

Routes Hermes through the local ``claude`` binary (subprocess) instead of
api.anthropic.com. Auth is handled by the ``claude`` CLI itself
(``~/.claude/.credentials.json``).

Loaded by Hermes' user-plugin discovery
(``providers/__init__.py::_discover_providers``) on the first
``get_provider_profile()`` call. By that point hermes core is fully
imported, so :func:`apply_patches` can mutate the dispatch dicts and
wrap the dispatch functions in place.

Two side effects on import:

1. Register a :class:`ProviderProfile` so the rest of Hermes treats
   ``claude-cli`` as a known provider (config validation, model picker,
   ``hermes auth list``, etc.).
2. Apply six monkey-patches so the dispatch path swaps in
   :class:`adapter.ClaudeCliAdapter` instead of an HTTP-backed client.
"""

from __future__ import annotations

import logging

from providers import register_provider
from providers.base import ProviderProfile

from .adapter import ClaudeCliAdapter, CLAUDE_CLI_MARKER_BASE_URL  # re-export for convenience
from ._patches import apply_patches, patch_targets_landed  # noqa: F401 — public API

logger = logging.getLogger(__name__)


class ClaudeCliProfile(ProviderProfile):
    """Claude Code CLI — external subprocess, no REST models endpoint."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        # The `claude` CLI does not expose a /v1/models endpoint. Users can
        # run `claude /model` themselves to inspect availability.
        return None


claude_cli = ClaudeCliProfile(
    name="claude-cli",
    aliases=("claude-code-cli", "claude-subprocess"),
    # chat_completions so dispatch in run_agent.py routes through
    # _create_openai_client where ClaudeCliAdapter is swapped in. The
    # adapter itself converts Hermes' OpenAI-shaped messages to the
    # ``claude -p`` argv contract.
    api_mode="chat_completions",
    # Sentinel base_url — never used as a real URL. Dispatch checks
    # ``base_url.startswith("claude-cli://")`` and routes to the subprocess
    # adapter instead of httpx/OpenAI.
    base_url=CLAUDE_CLI_MARKER_BASE_URL,
    auth_type="external_process",
    env_vars=(),  # No API keys; the `claude` binary holds creds itself.
    default_aux_model="claude-haiku-4-5",
)

register_provider(claude_cli)


# Apply all six monkey-patches now that the profile is registered.
# ``apply_patches`` is idempotent — re-importing the plugin (e.g. from
# tests) won't double-wrap.
try:
    apply_patches()
except Exception as exc:  # pragma: no cover — defensive
    logger.warning("claude-cli plugin: apply_patches failed: %s", exc)


__all__ = [
    "ClaudeCliAdapter",
    "ClaudeCliProfile",
    "CLAUDE_CLI_MARKER_BASE_URL",
    "apply_patches",
    "patch_targets_landed",
    "claude_cli",
]
