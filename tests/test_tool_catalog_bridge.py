"""Unit tests for ``tool_catalog_bridge``.

No subprocess, no real Hermes — exercises the bridge against in-memory
catalog/executor providers so we can validate name sanitization, schema
pass-through, async dispatch off-loop, and error handling.
"""

from __future__ import annotations

import asyncio

import pytest

import tool_catalog_bridge as tcb


# ---------------------------------------------------------------------------
# Name sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hermes_name,expected_mcp",
    [
        ("memory", "mcp__hermes__memory"),
        ("skills.bring", "mcp__hermes__skills_bring"),
        ("hermes.skill.bring", "mcp__hermes__hermes_skill_bring"),
        ("foo-bar_baz", "mcp__hermes__foo-bar_baz"),
        ("with space", "mcp__hermes__with_space"),
        ("emoji🤖tool", "mcp__hermes__emoji_tool"),
    ],
)
def test_sanitize_name(hermes_name, expected_mcp):
    assert tcb.sanitize_name(hermes_name) == expected_mcp


def test_sanitize_name_empty_input_falls_back():
    # All-special-chars input — sanitizer should emit at least *something*
    # so the MCP server doesn't end up with a duplicate-empty-name list.
    # "..." → "___" → "mcp__hermes__" + "___"
    assert tcb.sanitize_name("...") == "mcp__hermes_____"
    # Truly empty after replacement (impossible in practice, but tested):
    assert tcb.sanitize_name("") == "mcp__hermes__tool"


# ---------------------------------------------------------------------------
# is_valid_schema
# ---------------------------------------------------------------------------


def test_is_valid_schema_object():
    assert tcb.is_valid_schema({"type": "object", "properties": {}})


def test_is_valid_schema_ref_or_anyof():
    assert tcb.is_valid_schema({"$ref": "#/$defs/X"})
    assert tcb.is_valid_schema({"anyOf": [{"type": "string"}]})


def test_is_valid_schema_rejects_garbage():
    assert not tcb.is_valid_schema(None)
    assert not tcb.is_valid_schema({})
    assert not tcb.is_valid_schema({"description": "no type"})
    assert not tcb.is_valid_schema("a string")


# ---------------------------------------------------------------------------
# Catalog translation
# ---------------------------------------------------------------------------


def _hermes_tool(name, description="", parameters=None):
    if parameters is None:
        parameters = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def test_catalog_translates_openai_format_to_mcp():
    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [
            _hermes_tool("memory", "Memory ops", {"type": "object", "properties": {"action": {"type": "string"}}}),
            _hermes_tool("skills.bring", "Add to a list"),
        ],
        executor=lambda *a, **k: "noop",
    )
    out = bridge.catalog()
    assert [t.name for t in out] == ["mcp__hermes__memory", "mcp__hermes__skills_bring"]
    assert out[0].description == "Memory ops"
    # Schema pass-through: the dict is the same object reference (no
    # transform). Asserting structural equality is enough.
    assert out[0].input_schema["properties"]["action"] == {"type": "string"}


def test_catalog_default_schema_for_missing_parameters():
    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [
            {"type": "function", "function": {"name": "no_schema", "description": "x"}},
        ],
        executor=lambda *a, **k: "x",
    )
    out = bridge.catalog()
    assert len(out) == 1
    assert out[0].input_schema == {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }


def test_catalog_skips_unrecognized_entries():
    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [
            "not-a-dict",
            {"type": "tool", "name": "wrong-shape"},  # missing function wrapper, no top-level name
            _hermes_tool("good"),
        ],
        executor=lambda *a, **k: "x",
    )
    out = bridge.catalog()
    assert len(out) == 1
    assert out[0].name == "mcp__hermes__good"


def test_catalog_collision_keeps_first():
    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [
            _hermes_tool("foo.bar"),
            _hermes_tool("foo_bar"),  # sanitizes to the same MCP name
        ],
        executor=lambda *a, **k: "x",
    )
    out = bridge.catalog()
    assert len(out) == 1
    assert out[0].name == "mcp__hermes__foo_bar"


def test_catalog_empty_when_provider_unavailable():
    bridge = tcb.ToolCatalogBridge()
    assert bridge.catalog() == []


def test_catalog_empty_on_provider_exception():
    def boom():
        raise RuntimeError("provider failed")

    bridge = tcb.ToolCatalogBridge()
    bridge.configure(catalog_provider=boom, executor=lambda *a, **k: "x")
    assert bridge.catalog() == []


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def test_dispatch_resolves_reverse_map_and_invokes_sync_executor():
    received = []

    def executor(name, args, session):
        received.append((name, args, session))
        return f"called {name} with {args}"

    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [_hermes_tool("skills.bring")],
        executor=executor,
    )
    # Build the reverse map.
    bridge.catalog()
    out = asyncio.run(bridge.dispatch("mcp__hermes__skills_bring", {"item": "milk"}, None))
    assert out == "called skills.bring with {'item': 'milk'}"
    assert received[0][0] == "skills.bring"


def test_dispatch_rebuilds_catalog_if_unknown_name():
    """First catalog() returns nothing; second returns the tool. Dispatch
    should rebuild before giving up."""
    counter = {"n": 0}

    def provider(_session=None):
        counter["n"] += 1
        if counter["n"] == 1:
            return []
        return [_hermes_tool("late_tool")]

    def executor(name, args, session):
        return name

    bridge = tcb.ToolCatalogBridge()
    bridge.configure(catalog_provider=provider, executor=executor)
    bridge.catalog()  # first call: empty

    out = asyncio.run(bridge.dispatch("mcp__hermes__late_tool", {}, None))
    assert out == "late_tool"


def test_dispatch_unknown_tool_raises():
    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [_hermes_tool("a")],
        executor=lambda *a, **k: "x",
    )
    bridge.catalog()
    with pytest.raises(ValueError, match="unknown tool"):
        asyncio.run(bridge.dispatch("mcp__hermes__nope", {}, None))


def test_dispatch_without_configure_raises():
    bridge = tcb.ToolCatalogBridge()
    with pytest.raises(RuntimeError, match="configure"):
        asyncio.run(bridge.dispatch("mcp__hermes__x", {}, None))


def test_dispatch_supports_async_executor():
    received = []

    async def executor(name, args, session):
        await asyncio.sleep(0)
        received.append(name)
        return "async result"

    bridge = tcb.ToolCatalogBridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [_hermes_tool("async_tool")],
        executor=executor,
    )
    bridge.catalog()
    out = asyncio.run(bridge.dispatch("mcp__hermes__async_tool", {}, None))
    assert out == "async result"
    assert received == ["async_tool"]


# ---------------------------------------------------------------------------
# install_into_runtime — light integration with the loopback singleton
# ---------------------------------------------------------------------------


def test_install_into_runtime_swaps_providers():
    import mcp_loopback

    bridge = tcb.get_bridge()
    bridge.configure(
        catalog_provider=lambda _session=None: [_hermes_tool("installed_check")],
        executor=lambda *a, **k: "ok",
    )

    rt = mcp_loopback.get_runtime()
    try:
        tcb.install_into_runtime(rt)
        names = [t.name for t in rt.providers.catalog()]
        assert "mcp__hermes__installed_check" in names
        assert "echo" not in names  # stub catalog gone
    finally:
        mcp_loopback.shutdown_runtime()
