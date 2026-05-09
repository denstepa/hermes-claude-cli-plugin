"""Unit tests for ``mcp_loopback``.

Two layers:

* Pure-Python (no subprocess, no MCP SDK required) — exercise
  :class:`SessionContextStore` directly. These run on every CI box.
* Live-server tests — start the singleton, hit it with an MCP
  ``initialize``/``tools/list``/``tools/call`` round-trip via raw
  HTTP. Skipped if the ``mcp`` SDK isn't installed (degrade-don't-fail
  matches the rest of the plugin's test conventions).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

import mcp_loopback as mcp_lb


# ---------------------------------------------------------------------------
# SessionContextStore — pure Python, no SDK dependency
# ---------------------------------------------------------------------------


def test_session_store_register_lookup_drop():
    store = mcp_lb.SessionContextStore(ttl_seconds=60)
    ctx = mcp_lb.SessionContext(session_key="abc")
    store.register(ctx)
    assert store.lookup("abc") is ctx
    store.drop("abc")
    assert store.lookup("abc") is None


def test_session_store_ttl_eviction():
    # Tiny TTL so the test stays fast; backdate created_at to force eviction.
    store = mcp_lb.SessionContextStore(ttl_seconds=0.05)
    ctx = mcp_lb.SessionContext(session_key="x")
    ctx.created_at = time.time() - 10
    store.register(ctx)
    # Register triggered eviction; the just-registered one was inserted
    # AFTER the eviction pass with a stale timestamp, so the next lookup
    # will see it expired and drop it.
    assert store.lookup("x") is None


def test_session_store_concurrent_register_lookup():
    store = mcp_lb.SessionContextStore(ttl_seconds=60)
    errors: list[Exception] = []

    def writer(i: int):
        try:
            for _ in range(100):
                store.register(mcp_lb.SessionContext(session_key=f"s{i}"))
        except Exception as exc:  # pragma: no cover — surface any race
            errors.append(exc)

    def reader(i: int):
        try:
            for _ in range(100):
                store.lookup(f"s{i}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=reader, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------------------
# Live server tests
# ---------------------------------------------------------------------------


pytest_mcp_sdk = pytest.importorskip("mcp")
pytest_uvicorn = pytest.importorskip("uvicorn")
pytest_starlette = pytest.importorskip("starlette")


@pytest.fixture
def runtime():
    """Start a fresh singleton, tear it down at the end of the test."""
    rt = mcp_lb.get_runtime()
    yield rt
    mcp_lb.shutdown_runtime()


def _http(url, *, method="POST", body=None, headers=None, timeout=5):
    req = urllib.request.Request(
        url,
        method=method,
        data=body,
        headers=headers or {},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers or {})


def test_runtime_starts_and_binds_localhost(runtime):
    assert runtime.host == "127.0.0.1"
    assert 1024 < runtime.port < 65536
    assert runtime.base_url.endswith("/mcp")
    # Owner token is base64url, 32 random bytes → ~43 chars.
    assert len(runtime.owner_token) >= 32
    assert runtime.owner_token != runtime.non_owner_token


def test_unauth_returns_401(runtime):
    status, _, _ = _http(runtime.base_url, body=b"{}")
    assert status == 401


def test_wrong_token_returns_401(runtime):
    status, _, _ = _http(
        runtime.base_url,
        body=b"{}",
        headers={"Authorization": "Bearer not-the-right-token"},
    )
    assert status == 401


def _initialize_body() -> bytes:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        }
    ).encode()


def test_authed_initialize_returns_200(runtime):
    status, body, _ = _http(
        runtime.base_url,
        body=_initialize_body(),
        headers={
            "Authorization": f"Bearer {runtime.owner_token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    assert status == 200, body
    payload = json.loads(body)
    assert payload["jsonrpc"] == "2.0"
    assert "result" in payload
    assert payload["result"]["serverInfo"]["name"] == "hermes-claude-cli-loopback"


def test_runtime_singleton_idempotent(runtime):
    again = mcp_lb.get_runtime()
    assert again is runtime


def test_set_providers_swaps_dispatch(runtime):
    """Phase 3 hook: bridge swaps providers after runtime is up."""
    received: list = []

    def custom_catalog():
        return [
            mcp_lb.LoopbackTool(
                name="custom_tool",
                description="x",
                input_schema={"type": "object", "properties": {}},
            )
        ]

    async def custom_dispatch(name, args, sess):
        received.append((name, args))
        return f"custom: {args}"

    runtime.set_providers(catalog=custom_catalog, dispatch=custom_dispatch)
    assert runtime.providers.catalog()[0].name == "custom_tool"
    # Calling the dispatcher directly is enough for unit-level coverage;
    # the e2e roundtrip is exercised in test_adapter_tools.
    import asyncio
    out = asyncio.run(custom_dispatch("custom_tool", {"k": "v"}, None))
    assert out == "custom: {'k': 'v'}"
    assert received == [("custom_tool", {"k": "v"})]


def test_shutdown_is_idempotent():
    rt = mcp_lb.get_runtime()
    mcp_lb.shutdown_runtime()
    # Second shutdown is a no-op (singleton already None).
    mcp_lb.shutdown_runtime()


def test_get_runtime_after_shutdown_starts_fresh():
    rt1 = mcp_lb.get_runtime()
    p1 = rt1.port
    mcp_lb.shutdown_runtime()
    rt2 = mcp_lb.get_runtime()
    # Different runtime instance; port may collide on a quiet box (the
    # OS often hands the same ephemeral port back) so we don't assert
    # port inequality — only that the runtime is a fresh object.
    assert rt2 is not rt1
    mcp_lb.shutdown_runtime()
