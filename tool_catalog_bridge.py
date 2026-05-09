"""Bridge between Hermes' tool catalog and the MCP loopback server.

Translates in both directions:

* **Catalog (Hermes → MCP).** Hermes ships OpenAI-format tool descriptors
  (``{"type": "function", "function": {"name", "description", "parameters"}}``).
  The bridge prefixes names with ``mcp__hermes__``, sanitizes any
  characters MCP rejects, and re-shapes ``parameters`` → ``inputSchema``.

* **Dispatch (MCP → Hermes).** When ``claude -p`` invokes a tool, the
  bridge resolves the MCP-prefixed name back to Hermes' canonical name
  via a reverse map and invokes Hermes' synchronous executor through
  ``loop.run_in_executor`` so the MCP server's event loop is never
  blocked. Results are wrapped into MCP ``CallToolResult`` shape.

The bridge is installed into the loopback runtime via
:meth:`McpLoopbackRuntime.set_providers`. Until the bridge is installed
(or if patches into Hermes don't land), the runtime falls back to its
stub catalog — fail-loud rather than silent degradation.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

# Hermes loads this module under a synthesized package name; relative
# imports resolve through the plugin dir. Pytest with --import-mode=importlib
# loads it flat (top-level), so absolute imports work there. Try both so
# the same source works in both contexts. (Same dance the adapter's
# _patches.py does — see ``from .adapter`` / ``from adapter`` there.)
try:
    from .mcp_loopback import LoopbackTool, SessionContext
except ImportError:
    from mcp_loopback import LoopbackTool, SessionContext  # type: ignore[no-redef]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider protocols (set by the patches in Phase 3)
# ---------------------------------------------------------------------------


# Hermes' OpenAI-format catalog: list of dicts shaped like
#   {"type": "function", "function": {"name": str, "description": str,
#                                      "parameters": <JSON Schema>}}
HermesToolCatalog = list[dict[str, Any]]
# Catalog provider: takes the resolved session context (which carries an
# AIAgent reference) so the right per-agent toolset is returned. Returns
# an empty list if the session/agent is unavailable.
HermesCatalogProvider = Callable[[SessionContext | None], HermesToolCatalog]

# Hermes-side executor. Sync per phase-0 discovery (run_agent.py:9473
# AIAgent._invoke_tool is a synchronous method). The bridge dispatches it
# off-loop via run_in_executor. Returns a string (Hermes tool results are
# strings, often JSON-encoded).
HermesToolExecutor = Callable[[str, dict[str, Any], SessionContext | None], str]


# ---------------------------------------------------------------------------
# Name sanitization
# ---------------------------------------------------------------------------


_MCP_NAME_OK = re.compile(r"^[A-Za-z0-9_-]+$")
_MCP_PREFIX = "mcp__hermes__"


def sanitize_name(hermes_name: str) -> str:
    """Convert a Hermes tool name into the MCP-visible identifier.

    Hermes names may contain ``.`` (``skills.bring``) or other characters
    MCP rejects. We replace any non-alphanumeric / hyphen / underscore
    with ``_``, then prefix ``mcp__hermes__``. The double-prefix is
    intentional: ``mcp__hermes__`` is the namespace claude sees, and the
    Hermes-side namespace can repeat (``mcp__hermes__hermes_skill_bring``).
    """
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", hermes_name)
    if not safe:
        safe = "tool"
    return f"{_MCP_PREFIX}{safe}"


def is_valid_schema(parameters: Any) -> bool:
    """Cheap structural validation — JSON-Schema-ish dict with ``type``.

    We don't try to validate fully; the goal is to skip obviously broken
    entries (``None``, empty dict) so the MCP server doesn't reject the
    tools/list response wholesale because one tool has a bad schema.
    """
    if not isinstance(parameters, dict):
        return False
    if "type" not in parameters and "$ref" not in parameters and "anyOf" not in parameters:
        # Hermes always sets ``type: object`` at the top level for tool
        # parameters, so missing it = malformed.
        return False
    return True


# ---------------------------------------------------------------------------
# The bridge
# ---------------------------------------------------------------------------


@dataclass
class BridgeMappingRecord:
    """One row in the reverse map: MCP-visible name → Hermes name."""

    mcp_name: str
    hermes_name: str
    description: str
    input_schema: dict[str, Any]


class ToolCatalogBridge:
    """Translates between Hermes' tool catalog and the MCP loopback.

    Stateful in two ways:

    * Holds the reverse name map (mcp_name → hermes_name). The map is
      rebuilt on each ``catalog()`` call so dynamic registrations
      (e.g. plugin-loaded tools mid-session) are picked up.
    * Holds references to the catalog/executor providers, swappable
      via ``configure``. Lets the patches install real Hermes-backed
      providers after the loopback runtime is already up.
    """

    def __init__(self) -> None:
        self._catalog_provider: HermesCatalogProvider | None = None
        self._executor: HermesToolExecutor | None = None
        # Reverse map kept across catalog() calls so dispatch() can
        # resolve names without forcing another catalog rebuild.
        self._reverse_map: dict[str, BridgeMappingRecord] = {}

    def configure(
        self,
        *,
        catalog_provider: HermesCatalogProvider,
        executor: HermesToolExecutor,
    ) -> None:
        """Install the Hermes-backed providers (Phase 3 hook).

        Idempotent: re-calling overwrites and rebuilds the reverse map
        on next ``catalog()`` call.
        """
        self._catalog_provider = catalog_provider
        self._executor = executor
        self._reverse_map = {}

    def is_configured(self) -> bool:
        return self._catalog_provider is not None and self._executor is not None

    # ----- catalog (Hermes → MCP) --------------------------------------

    def catalog(self, session: SessionContext | None = None) -> list[LoopbackTool]:
        """Return the MCP-shaped tool list. Rebuilds the reverse map.

        ``session`` carries the AIAgent reference; the configured
        provider uses it to return that agent's enabled toolset rather
        than a global one.
        """
        if self._catalog_provider is None:
            return []

        try:
            hermes_tools = self._catalog_provider(session)
        except Exception as exc:
            logger.warning("hermes catalog provider raised: %s", exc)
            return []

        new_map: dict[str, BridgeMappingRecord] = {}
        out: list[LoopbackTool] = []
        for entry in hermes_tools or []:
            tool_def = self._extract_tool_def(entry)
            if tool_def is None:
                continue
            name, description, parameters = tool_def
            mcp_name = sanitize_name(name)

            # Collisions: if two Hermes tools sanitize to the same MCP
            # name, keep the first and warn. Realistically this only
            # happens if Hermes registers ``foo.bar`` and ``foo_bar``
            # simultaneously, which it shouldn't.
            if mcp_name in new_map:
                logger.warning(
                    "tool name collision: hermes %r and %r both map to %r — "
                    "keeping the first",
                    new_map[mcp_name].hermes_name, name, mcp_name,
                )
                continue

            record = BridgeMappingRecord(
                mcp_name=mcp_name,
                hermes_name=name,
                description=description,
                input_schema=parameters,
            )
            new_map[mcp_name] = record
            out.append(
                LoopbackTool(
                    name=mcp_name,
                    description=description,
                    input_schema=parameters,
                )
            )

        self._reverse_map = new_map
        return out

    @staticmethod
    def _extract_tool_def(
        entry: Any,
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Pull (name, description, schema) out of one Hermes catalog entry.

        Hermes always wraps tool defs as ``{"type": "function", "function": {...}}``
        (model_tools.py registry generation). Anything else is malformed
        and gets dropped to keep the MCP catalog clean.
        """
        if not isinstance(entry, dict):
            return None
        if entry.get("type") != "function":
            return None
        function = entry.get("function")
        if not isinstance(function, dict):
            return None
        name = function.get("name")
        if not isinstance(name, str) or not name:
            return None
        description = function.get("description") or ""
        parameters = function.get("parameters")
        if not is_valid_schema(parameters):
            # Hermes tools without a schema get a permissive default so
            # MCP doesn't drop them. The model can still call them; args
            # validation falls to the executor.
            parameters = {"type": "object", "properties": {}, "additionalProperties": True}
        return str(name), str(description), parameters

    # ----- dispatch (MCP → Hermes) -------------------------------------

    async def dispatch(
        self,
        mcp_name: str,
        arguments: dict[str, Any],
        session: SessionContext | None,
    ) -> Any:
        """Resolve the MCP name and run the Hermes executor off-loop.

        Returns whatever the Hermes executor returned (string or dict).
        The loopback's content-block helper handles serialization.
        """
        if self._executor is None:
            raise RuntimeError(
                "tool_catalog_bridge: dispatch called before configure() — "
                "the Hermes patches did not land"
            )

        # Resolve the reverse map. If the caller invoked a tool that
        # appeared in a stale catalog (e.g. dynamic toolset shrunk), rebuild
        # once before failing — passing the session so the rebuild sees
        # the right per-agent toolset.
        record = self._reverse_map.get(mcp_name)
        if record is None:
            self.catalog(session)  # rebuilds the reverse map as a side effect
            record = self._reverse_map.get(mcp_name)
        if record is None:
            raise ValueError(
                f"unknown tool {mcp_name!r}; not present in current Hermes catalog"
            )

        executor = self._executor
        loop = asyncio.get_running_loop()

        if inspect.iscoroutinefunction(executor):
            # Future-proof: if a future Hermes version exposes an async
            # executor, await directly without trampolining through a
            # thread.
            return await executor(record.hermes_name, arguments, session)

        # Sync executor — push to the default thread pool so the event
        # loop (and other concurrent MCP requests) keep moving.
        def _run() -> Any:
            return executor(record.hermes_name, arguments, session)

        return await loop.run_in_executor(None, _run)


# ---------------------------------------------------------------------------
# Module-level singleton — the runtime/bridge are 1:1 per Hermes process,
# matching mcp_loopback's singleton lifecycle.
# ---------------------------------------------------------------------------


_bridge: ToolCatalogBridge | None = None
_bridge_lock_imported = False


def get_bridge() -> ToolCatalogBridge:
    """Return the process-wide bridge, creating it on first access."""
    global _bridge
    if _bridge is None:
        _bridge = ToolCatalogBridge()
    return _bridge


def install_into_runtime(runtime: Any) -> None:
    """Wire the bridge into a live :class:`McpLoopbackRuntime`.

    Once installed, the runtime's stub catalog is replaced and all MCP
    tools/list and tools/call traffic flows through the bridge.

    Safe to call before or after ``configure`` — the bridge returns an
    empty catalog until the patches install providers, which gives a
    clean error rather than a phantom tool list.
    """
    bridge = get_bridge()

    runtime.set_providers(
        catalog=bridge.catalog,
        dispatch=bridge.dispatch,
    )


__all__ = [
    "BridgeMappingRecord",
    "HermesCatalogProvider",
    "HermesToolCatalog",
    "HermesToolExecutor",
    "ToolCatalogBridge",
    "get_bridge",
    "install_into_runtime",
    "is_valid_schema",
    "sanitize_name",
]
