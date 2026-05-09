"""Unit tests for the JSONL stream parser.

We don't spawn a real claude subprocess here — instead we monkey-patch
``asyncio.create_subprocess_exec`` to feed canned JSONL events through a
fake process object. That gives us tight control over edge cases:
malformed lines, mid-stream errors, missing terminal events, etc.
"""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import adapter as adapter_mod


# ---------------------------------------------------------------------------
# Test scaffolding: a fake asyncio subprocess driven by canned events.
# ---------------------------------------------------------------------------


class _FakeReader:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        if not self._lines:
            return b""
        return self._lines.pop(0)

    async def read(self) -> bytes:
        # Used for stderr drain at the end of the parse loop. Concatenate
        # remaining lines so the parser surfaces stderr in ClaudeCliFailed.
        out = b"".join(self._lines)
        self._lines = []
        return out


class _FakeWriter:
    """Stand-in for asyncio's StreamWriter — only the methods the parser uses."""

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeProc:
    def __init__(self, lines: list[bytes], stderr: bytes = b"", returncode: int = 0):
        self.stdout = _FakeReader(lines)
        self.stderr = _FakeReader([stderr] if stderr else [])
        self.stdin = _FakeWriter()
        self._returncode = returncode

    async def wait(self) -> int:
        return self._returncode

    def kill(self) -> None:
        pass


def _make_event_lines(events: list[dict]) -> list[bytes]:
    return [(json.dumps(e) + "\n").encode() for e in events]


def _system_init(session_id="abc"):
    return {"type": "system", "subtype": "init", "session_id": session_id}


def _assistant_text(text):
    return {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": text}]},
    }


def _tool_use(name, input_):
    return {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": name, "input": input_, "id": "t1"}]},
    }


def _tool_result(text):
    return {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": text}], "tool_use_id": "t1"}]},
    }


def _result_event(*, subtype="success", is_error=False, result_text="done", input_tokens=10, output_tokens=20, cost=0.01, dur_ms=1234):
    return {
        "type": "result",
        "subtype": subtype,
        "is_error": is_error,
        "result": result_text,
        "duration_ms": dur_ms,
        "total_cost_usd": cost,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def _run_iterator_with_events(events, *, returncode=0, stderr=b""):
    """Drive the parser with canned events; return the chunks list."""
    iterator = adapter_mod._JsonlStreamIterator(
        argv=["fake"],
        env={},
        prompt="hello",
        cwd=os.getcwd(),
        timeout=10.0,
        model="test-model",
    )
    fake_proc = _FakeProc(_make_event_lines(events), stderr=stderr, returncode=returncode)

    async def _fake_create(*args, **kwargs):
        return fake_proc

    with patch.object(asyncio, "create_subprocess_exec", side_effect=_fake_create):
        return list(iterator)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_parser_emits_text_delta_then_finish():
    chunks = _run_iterator_with_events([
        _system_init(),
        _assistant_text("Hello, world!"),
        _result_event(),
    ])
    assert len(chunks) == 2
    # Chunk 0 — content delta
    assert chunks[0].choices[0].delta.content == "Hello, world!"
    assert chunks[0].choices[0].finish_reason is None
    # Chunk 1 — finish + usage
    assert chunks[1].choices[0].finish_reason == "stop"
    assert chunks[1].usage is not None
    assert chunks[1].usage.prompt_tokens == 10
    assert chunks[1].usage.completion_tokens == 20
    assert chunks[1].usage.total_cost_usd == 0.01


def test_parser_skips_tool_use_and_tool_result_blocks():
    """tool_use / tool_result events are between claude and its own MCP
    server, not surfaced to Hermes."""
    chunks = _run_iterator_with_events([
        _system_init(),
        _assistant_text("Calling tool..."),
        _tool_use("mcp__hermes__echo", {"message": "x"}),
        _tool_result("echoed: x"),
        _assistant_text("Calling tool... All done."),
        _result_event(),
    ])
    # Expected: 2 text deltas (one per *new* assistant content) + 1 final.
    assert len(chunks) == 3
    contents = [c.choices[0].delta.content for c in chunks if c.choices[0].delta and c.choices[0].delta.content]
    # First chunk: "Calling tool..."
    assert contents[0] == "Calling tool..."
    # Second chunk: only the suffix (" All done.") because the parser
    # de-duplicates against the accumulated prefix.
    assert contents[1] == " All done."


def test_parser_handles_malformed_jsonl_lines():
    """A malformed line is skipped at DEBUG level rather than crashing."""
    bad = b"this is not json\n"
    iterator = adapter_mod._JsonlStreamIterator(
        argv=["fake"], env={}, prompt="", cwd=os.getcwd(), timeout=10.0, model="m"
    )
    lines = [bad] + _make_event_lines([_assistant_text("ok"), _result_event()])
    fake_proc = _FakeProc(lines)

    async def _fake_create(*a, **k):
        return fake_proc

    with patch.object(asyncio, "create_subprocess_exec", side_effect=_fake_create):
        chunks = list(iterator)
    contents = [c.choices[0].delta.content for c in chunks if c.choices[0].delta and c.choices[0].delta.content]
    assert contents == ["ok"]


def test_parser_marks_error_max_turns_as_length():
    chunks = _run_iterator_with_events([
        _system_init(),
        _assistant_text("Trying..."),
        _result_event(subtype="error_max_turns", is_error=True),
    ])
    assert chunks[-1].choices[0].finish_reason == "length"


def test_parser_marks_other_errors_as_error():
    chunks = _run_iterator_with_events([
        _system_init(),
        _result_event(subtype="error_other", is_error=True),
    ])
    assert chunks[-1].choices[0].finish_reason == "error"


def test_parser_raises_on_nonzero_exit():
    """If the subprocess exits non-zero we surface ClaudeCliFailed with stderr."""
    iterator = adapter_mod._JsonlStreamIterator(
        argv=["fake"], env={}, prompt="", cwd=os.getcwd(), timeout=10.0, model="m"
    )
    # No result event but rc=2 with stderr — common failure shape when
    # claude's auth fails before it reaches the agent loop.
    fake_proc = _FakeProc([], stderr=b"oh no the auth", returncode=2)

    async def _fake_create(*a, **k):
        return fake_proc

    with patch.object(asyncio, "create_subprocess_exec", side_effect=_fake_create):
        with pytest.raises(adapter_mod.ClaudeCliFailed) as exc_info:
            list(iterator)
    assert "oh no the auth" in str(exc_info.value)


def test_parser_emits_session_id_when_present():
    chunks = _run_iterator_with_events([
        _system_init(session_id="my-session-uuid"),
        _assistant_text("hi"),
        _result_event(),
    ])
    assert chunks[0].id == "my-session-uuid"
    assert chunks[1].id == "my-session-uuid"


def test_parser_handles_empty_assistant_content_block():
    chunks = _run_iterator_with_events([
        _system_init(),
        {"type": "assistant", "message": {"content": []}},  # no content
        _assistant_text("real text"),
        _result_event(),
    ])
    contents = [c.choices[0].delta.content for c in chunks if c.choices[0].delta and c.choices[0].delta.content]
    assert contents == ["real text"]


# ---------------------------------------------------------------------------
# _run_async — async-vs-sync caller adapter
# ---------------------------------------------------------------------------


def test_run_async_no_loop():
    async def coro():
        return 42

    assert adapter_mod._run_async(coro()) == 42


def test_run_async_inside_running_loop():
    """If a loop is already running, _run_async dispatches to a thread."""
    async def outer():
        async def inner():
            return "inner-result"

        # Calling _run_async from inside an active loop should not raise
        # "asyncio.run() cannot be called from a running event loop".
        return adapter_mod._run_async(inner())

    assert asyncio.run(outer()) == "inner-result"


def test_run_async_propagates_exceptions():
    async def boom():
        raise ValueError("kapow")

    with pytest.raises(ValueError, match="kapow"):
        adapter_mod._run_async(boom())
