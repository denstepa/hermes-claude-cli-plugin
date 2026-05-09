"""Concurrency tests for the loopback runtime.

Two parallel ``complete()``-equivalent calls in the same Hermes process
must:

1. Share the same loopback runtime (singleton, one HTTP server, one port).
2. Use distinct session keys so tool dispatches don't cross-pollute.
3. Resolve to their *own* AIAgent reference via SessionContext.

We don't spawn real claude subprocesses — the test exercises the
loopback's `_resolve_session` + `bridge.dispatch` flow by talking to
the loopback directly via the lowlevel ``Server.request_handlers`` if
available. For a simpler integration check, we use the bridge directly
since that's where the per-session routing lives.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import _patches as patches
import mcp_loopback as mcp_lb
import tool_catalog_bridge as tcb


@pytest.fixture(autouse=True)
def _bridge_configured():
    """Patch G/H landed for every test in this file."""
    bridge = tcb.get_bridge()
    bridge._catalog_provider = None
    bridge._executor = None
    patches._patch_expose_tool_bridge()
    yield
    bridge._catalog_provider = None
    bridge._executor = None


def _make_agent(name: str, expected_message: str):
    """Fake AIAgent that returns its name + the message it received.

    Catalog includes a single ``echo_tool``; ``_invoke_tool`` records
    invocations so the test can assert per-agent isolation.
    """
    seen: list[tuple[str, dict]] = []

    def _invoke_tool(tname, args, task_id, tool_call_id, *, messages, pre_tool_block_checked):
        seen.append((tname, args))
        return f"agent={name} got={args.get('message', '?')}"

    agent = SimpleNamespace(
        tools=[{
            "type": "function",
            "function": {
                "name": "echo_tool",
                "description": f"echo for {name}",
                "parameters": {"type": "object", "properties": {"message": {"type": "string"}}},
            },
        }],
        _invoke_tool=_invoke_tool,
    )
    return agent, seen


def test_two_concurrent_sessions_dispatch_to_correct_agents():
    """Register two SessionContexts with different agents, fire two
    parallel bridge.dispatch() calls, assert each lands on the right
    agent.

    The MCP-server loop typically resolves session by reading
    request_context.scope.state['session_key'] populated by the auth
    middleware. We bypass that here and pass the session directly to
    bridge.dispatch — which is what the MCP handler does after
    ``_resolve_session`` returns.
    """
    rt = mcp_lb.get_runtime()
    bridge = tcb.get_bridge()

    agent_a, seen_a = _make_agent("A", "for-A")
    agent_b, seen_b = _make_agent("B", "for-B")

    sess_a = mcp_lb.SessionContext(session_key="key-A", agent_handle=agent_a)
    sess_b = mcp_lb.SessionContext(session_key="key-B", agent_handle=agent_b)
    rt.session_store.register(sess_a)
    rt.session_store.register(sess_b)

    # Build the catalog under each session — the reverse map will
    # contain the same MCP name (mcp__hermes__echo_tool), but dispatch
    # must execute against the right agent based on the session arg.
    bridge.catalog(sess_a)
    bridge.catalog(sess_b)

    async def _race():
        return await asyncio.gather(
            bridge.dispatch("mcp__hermes__echo_tool", {"message": "for-A"}, sess_a),
            bridge.dispatch("mcp__hermes__echo_tool", {"message": "for-B"}, sess_b),
        )

    try:
        result_a, result_b = asyncio.run(_race())
    finally:
        rt.session_store.drop("key-A")
        rt.session_store.drop("key-B")
        mcp_lb.shutdown_runtime()

    assert result_a == "agent=A got=for-A"
    assert result_b == "agent=B got=for-B"
    assert seen_a == [("echo_tool", {"message": "for-A"})]
    assert seen_b == [("echo_tool", {"message": "for-B"})]


def test_session_store_handles_parallel_register_and_drop():
    """A burst of concurrent register+drop calls must not lose entries
    or corrupt internal state."""
    store = mcp_lb.SessionContextStore(ttl_seconds=60)
    errors: list[BaseException] = []

    def worker(thread_id: int):
        try:
            for i in range(50):
                key = f"t{thread_id}-{i}"
                store.register(mcp_lb.SessionContext(session_key=key, agent_handle=thread_id))
                got = store.lookup(key)
                assert got is not None
                assert got.agent_handle == thread_id
                store.drop(key)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # All keys dropped — store should be empty.
    assert len(store) == 0
