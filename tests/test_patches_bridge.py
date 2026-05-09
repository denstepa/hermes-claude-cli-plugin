"""Pure-Python tests for the bridge-side patches (G/H).

These don't need hermes-agent on sys.path because the patches' closures
treat the AIAgent as an opaque object: catalog reads ``.tools``,
executor calls ``._invoke_tool``. We exercise both with a fake-AIAgent
SimpleNamespace so coverage is independent of upstream availability.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import _patches as patches
import mcp_loopback as mcp_lb


# ---------------------------------------------------------------------------
# _hermes_catalog_provider — Patch G closure
# ---------------------------------------------------------------------------


def test_catalog_provider_returns_empty_for_missing_session():
    assert patches._hermes_catalog_provider(None) == []


def test_catalog_provider_returns_empty_for_missing_agent():
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=None)
    assert patches._hermes_catalog_provider(sess) == []


def test_catalog_provider_returns_agent_tools():
    fake_agent = SimpleNamespace(
        tools=[
            {"type": "function", "function": {"name": "foo", "parameters": {"type": "object"}}},
        ],
    )
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=fake_agent)
    out = patches._hermes_catalog_provider(sess)
    assert len(out) == 1
    assert out[0]["function"]["name"] == "foo"


def test_catalog_provider_handles_non_list_tools_attr():
    fake_agent = SimpleNamespace(tools="oops, not a list")
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=fake_agent)
    assert patches._hermes_catalog_provider(sess) == []


# ---------------------------------------------------------------------------
# _hermes_tool_executor — Patch H closure
# ---------------------------------------------------------------------------


def test_executor_raises_without_session():
    with pytest.raises(RuntimeError, match="without a session"):
        patches._hermes_tool_executor("memory", {"action": "get"}, None)


def test_executor_raises_when_agent_handle_dead():
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=None)
    with pytest.raises(RuntimeError, match="AIAgent reference is unavailable"):
        patches._hermes_tool_executor("memory", {}, sess)


def test_executor_calls_invoke_tool_with_pre_block_check_and_empty_messages():
    captured = {}

    def fake_invoke(name, args, task_id, tool_call_id, *, messages, pre_tool_block_checked):
        captured["name"] = name
        captured["args"] = args
        captured["task_id"] = task_id
        captured["tool_call_id"] = tool_call_id
        captured["messages"] = messages
        captured["pre_tool_block_checked"] = pre_tool_block_checked
        return '{"ok":true}'

    fake_agent = SimpleNamespace(_invoke_tool=fake_invoke)
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=fake_agent)
    result = patches._hermes_tool_executor("memory", {"action": "get"}, sess)
    assert result == '{"ok":true}'
    assert captured == {
        "name": "memory",
        "args": {"action": "get"},
        "task_id": "",
        "tool_call_id": None,
        "messages": [],
        "pre_tool_block_checked": True,
    }


def test_executor_raises_if_agent_lacks_invoke_tool():
    fake_agent = SimpleNamespace()  # no _invoke_tool attribute
    sess = mcp_lb.SessionContext(session_key="x", agent_handle=fake_agent)
    with pytest.raises(RuntimeError, match="_invoke_tool not present"):
        patches._hermes_tool_executor("memory", {}, sess)


# ---------------------------------------------------------------------------
# _patch_expose_tool_bridge — runs configure on the singleton
# ---------------------------------------------------------------------------


def test_patch_expose_tool_bridge_configures_singleton():
    import tool_catalog_bridge as tcb

    bridge = tcb.get_bridge()
    # Reset (test isolation): the bridge persists across tests within
    # the same pytest run; force re-configuration.
    bridge._catalog_provider = None
    bridge._executor = None

    patches._patch_expose_tool_bridge()
    assert bridge.is_configured()
    # Idempotency: second call is a no-op.
    patches._patch_expose_tool_bridge()
    assert bridge.is_configured()
