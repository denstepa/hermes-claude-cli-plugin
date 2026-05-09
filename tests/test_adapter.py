"""Unit tests for the Claude Code CLI subprocess adapter.

The live ``test_live_round_trip`` test is skipped unless
``HERMES_RUN_LIVE_CLAUDE_CLI=1`` is set, since it spawns the real
``claude`` binary.
"""

import json
import os
import subprocess
from unittest.mock import MagicMock, patch

import pytest

import adapter as claude_cli_adapter
from adapter import (
    CLAUDE_CLI_ENV,
    ClaudeCliAdapter,
    ClaudeCliFailed,
    ClaudeCliNotInstalled,
    ClaudeCliTimeout,
    _FakeStreamIterator,
    flatten_messages,
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Strip claude-cli env overrides so tests see deterministic defaults."""
    monkeypatch.delenv(CLAUDE_CLI_ENV, raising=False)


def _mock_completed(stdout, returncode: int = 0, stderr: str = ""):
    cp = MagicMock()
    cp.returncode = returncode
    if isinstance(stdout, dict):
        cp.stdout = json.dumps(stdout)
    else:
        cp.stdout = stdout
    cp.stderr = stderr
    return cp


# ---------------------------------------------------------------------------
# flatten_messages
# ---------------------------------------------------------------------------


def test_flatten_messages_collects_system_and_transcript():
    prompt, system = flatten_messages(
        [
            {"role": "system", "content": "You are concise."},
            {"role": "system", "content": "Cwd: /tmp."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Bye"},
        ]
    )
    assert system == "You are concise.\n\nCwd: /tmp."
    assert prompt.startswith("User: Hi")
    assert "Assistant: Hello!" in prompt
    assert prompt.rstrip().endswith("User: Bye")


def test_flatten_messages_empty_returns_empty_strings():
    prompt, system = flatten_messages([])
    assert prompt == ""
    assert system == ""


def test_flatten_messages_handles_non_string_content():
    prompt, _system = flatten_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "hello"},
                                          {"type": "image_url", "url": "x"}]},
        ]
    )
    assert "hello" in prompt


# ---------------------------------------------------------------------------
# complete()
# ---------------------------------------------------------------------------


def test_complete_simple_user_prompt(tmp_path):
    adapter = ClaudeCliAdapter(workdir=str(tmp_path))
    payload = {
        "type": "result",
        "subtype": "success",
        "result": "Hello back!",
        "session_id": "sess-1",
        "is_error": False,
        "duration_ms": 500,
        "num_turns": 1,
        "total_cost_usd": 0.0001,
    }
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)) as run:
        out = adapter.complete(
            {
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "Hi!"}],
            }
        )
    argv = run.call_args.args[0]
    assert argv[0] == "claude" and argv[1] == "-p"
    assert "--output-format" in argv and "json" in argv
    assert "--max-turns" in argv and "1" in argv
    assert "--disallowed-tools" in argv and "*" in argv
    assert "--model" in argv and "claude-sonnet-4-5" in argv

    assert run.call_args.kwargs["input"].rstrip().endswith("User: Hi!")
    assert run.call_args.kwargs["text"] is True
    assert run.call_args.kwargs["capture_output"] is True
    assert run.call_args.kwargs["cwd"] == str(tmp_path)

    assert out["choices"][0]["message"]["content"] == "Hello back!"
    assert out["model"] == "claude-sonnet-4-5"
    assert out["usage"]["total_cost_usd"] == 0.0001
    assert out["claude_cli_raw"]["session_id"] == "sess-1"


def test_system_messages_become_system_prompt():
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "result": "ok", "is_error": False, "session_id": "x"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)) as run:
        adapter.complete(
            {
                "model": "sonnet",
                "messages": [
                    {"role": "system", "content": "You are concise."},
                    {"role": "system", "content": "Cwd: /tmp."},
                    {"role": "user", "content": "Hi"},
                ],
            }
        )
    argv = run.call_args.args[0]
    # ``--system-prompt`` replaces (not appends to) Claude Code's default
    # agentic prompt — see _build_argv for the rationale.
    assert "--append-system-prompt" not in argv
    sys_idx = argv.index("--system-prompt")
    sys_value = argv[sys_idx + 1]
    assert "You are concise." in sys_value
    assert "Cwd: /tmp." in sys_value


def test_no_system_prompt_uses_stub():
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "result": "ok", "is_error": False, "session_id": "x"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)) as run:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    argv = run.call_args.args[0]
    assert "--append-system-prompt" not in argv
    sys_idx = argv.index("--system-prompt")
    assert argv[sys_idx + 1] == "You are a helpful AI assistant."


def test_argv_includes_lean_mode_flags():
    """Sanity: the speed/cost-trim flags from _build_argv all land."""
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "result": "ok", "is_error": False, "session_id": "x"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)) as run:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    argv = run.call_args.args[0]
    assert "--strict-mcp-config" in argv
    assert "--mcp-config" in argv
    assert '{"mcpServers":{}}' in argv
    assert "--setting-sources" in argv
    assert "--disable-slash-commands" in argv
    assert "--tools" in argv
    assert "--no-session-persistence" in argv


def test_argv_with_tools_branch_has_correct_shape():
    """The tools-mode argv enables stream-json + MCP, drops the lean flags."""
    adapter = ClaudeCliAdapter()
    argv = adapter._build_argv_with_tools(
        model="claude-haiku-4-5",
        system="You are a Hermes runner.",
        mcp_config_path="/tmp/mcp.json",
    )
    # Required tools-mode flags
    assert "--output-format" in argv
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in argv
    assert "--setting-sources" in argv
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert "--allowedTools" in argv
    assert argv[argv.index("--allowedTools") + 1] == "mcp__hermes__*"
    assert "--strict-mcp-config" in argv
    assert "--mcp-config" in argv
    assert argv[argv.index("--mcp-config") + 1] == "/tmp/mcp.json"

    # `--permission-mode bypassPermissions` must NOT be present:
    # PoC validated that whitelist-only (--allowedTools) is sufficient
    # in headless mode, and bypass mode triggers auto-mode-classifier
    # blocks that surface as cryptic failures.
    assert "bypassPermissions" not in argv

    # Lean-mode-only flags must NOT be present:
    assert "--max-turns" not in argv
    assert "--disallowed-tools" not in argv
    assert "--disable-slash-commands" not in argv
    assert "--tools" not in argv  # whitelist via --allowedTools instead
    assert "--no-session-persistence" not in argv

    # `--system-prompt` REPLACE form is wrong here — claude needs its
    # own agentic baseline. We use --append-system-prompt instead.
    assert "--system-prompt" not in argv
    assert "--append-system-prompt" in argv


def test_argv_with_tools_omits_system_when_empty():
    adapter = ClaudeCliAdapter()
    argv = adapter._build_argv_with_tools(
        model="m",
        system="",
        mcp_config_path="/tmp/x.json",
    )
    assert "--append-system-prompt" not in argv


def test_subprocess_env_strips_credentials():
    """Critical: ANTHROPIC_API_KEY etc. must not leak into the subprocess
    so subscription billing stays the only auth path."""
    import os
    adapter = ClaudeCliAdapter()
    # Set fake creds in the parent env to verify they get stripped.
    sentinels = {
        "ANTHROPIC_API_KEY": "sk-ant-fake",
        "ANTHROPIC_AUTH_TOKEN": "fake-token",
        "CLAUDE_CODE_OAUTH_TOKEN": "fake-oauth",
        "AWS_BEARER_TOKEN_BEDROCK": "fake-bedrock",
    }
    saved = {k: os.environ.get(k) for k in sentinels}
    try:
        os.environ.update(sentinels)
        env = adapter._subprocess_env()
        for key in sentinels:
            assert key not in env, f"{key} leaked into subprocess env!"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_subprocess_env_passes_through_extras():
    adapter = ClaudeCliAdapter()
    env = adapter._subprocess_env(extra={
        "HERMES_MCP_TOKEN": "t-abc",
        "HERMES_MCP_SESSION_KEY": "s-def",
    })
    assert env["HERMES_MCP_TOKEN"] == "t-abc"
    assert env["HERMES_MCP_SESSION_KEY"] == "s-def"


def test_multi_turn_history_in_stdin():
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "result": "...", "is_error": False, "session_id": "x"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)) as run:
        adapter.complete(
            {
                "model": "sonnet",
                "messages": [
                    {"role": "user", "content": "What time is it?"},
                    {"role": "assistant", "content": "Around 19:24 UTC."},
                    {"role": "user", "content": "And the weather?"},
                ],
            }
        )
    stdin = run.call_args.kwargs["input"]
    assert "What time is it?" in stdin
    assert "Around 19:24 UTC." in stdin
    assert "And the weather?" in stdin
    assert stdin.index("What time is it?") < stdin.index("And the weather?")


def test_subprocess_returncode_nonzero_raises(tmp_path):
    adapter = ClaudeCliAdapter(workdir=str(tmp_path))
    cp = _mock_completed("{}", returncode=2, stderr="auth expired")
    with patch.object(claude_cli_adapter.subprocess, "run", return_value=cp), \
         pytest.raises(ClaudeCliFailed) as exc:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    assert "auth expired" in str(exc.value)


def test_is_error_true_in_payload_raises():
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "is_error": True, "result": "rate limited"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)), \
         pytest.raises(ClaudeCliFailed) as exc:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    assert "rate limited" in str(exc.value)


def test_non_json_stdout_raises_failed():
    adapter = ClaudeCliAdapter()
    cp = _mock_completed("not json at all", returncode=0)
    with patch.object(claude_cli_adapter.subprocess, "run", return_value=cp), \
         pytest.raises(ClaudeCliFailed) as exc:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    assert "non-JSON" in str(exc.value)


def test_missing_binary_raises_friendly_error(tmp_path):
    adapter = ClaudeCliAdapter(
        command="definitely-not-a-real-binary",
        workdir=str(tmp_path),
    )
    with pytest.raises(ClaudeCliNotInstalled) as exc:
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )
    assert "definitely-not-a-real-binary" in str(exc.value)


def test_timeout_raises_typed_error():
    adapter = ClaudeCliAdapter(timeout=1)

    def slow(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="claude", timeout=1)

    with patch.object(claude_cli_adapter.subprocess, "run", side_effect=slow), \
         pytest.raises(ClaudeCliTimeout):
        adapter.complete(
            {"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]}
        )


def test_health_check_when_binary_missing():
    adapter = ClaudeCliAdapter(command="definitely-not-a-real-binary")
    ok, msg = adapter.health_check()
    assert ok is False
    assert "not found" in msg.lower()


def test_chat_completions_create_returns_namespace():
    adapter = ClaudeCliAdapter()
    payload = {
        "type": "result",
        "result": "namespaced!",
        "is_error": False,
        "session_id": "ns-1",
        "usage": {"input_tokens": 3, "output_tokens": 5},
    }
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)):
        resp = adapter.chat.completions.create(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert resp.choices[0].message.content == "namespaced!"
    assert resp.choices[0].message.role == "assistant"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.prompt_tokens == 3
    assert resp.usage.completion_tokens == 5
    assert resp.usage.total_tokens == 8
    assert resp.model == "claude-haiku-4-5"


# ---------------------------------------------------------------------------
# Streaming facade — replaces the soft-fork's "no streaming" core patch
# ---------------------------------------------------------------------------


def test_chat_completions_create_stream_returns_iterator():
    adapter = ClaudeCliAdapter()
    payload = {
        "type": "result",
        "result": "streamed!",
        "is_error": False,
        "session_id": "stream-1",
        "usage": {"input_tokens": 2, "output_tokens": 4},
    }
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)):
        stream = adapter.chat.completions.create(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    assert isinstance(stream, _FakeStreamIterator)
    assert stream.response is None  # required by _capture_rate_limits

    chunks = list(stream)
    # Two chunks: one with content, one with finish_reason="stop".
    assert len(chunks) == 2

    content_chunk, final_chunk = chunks
    assert content_chunk.choices[0].delta.content == "streamed!"
    assert content_chunk.choices[0].delta.role == "assistant"
    assert content_chunk.choices[0].finish_reason is None
    assert content_chunk.choices[0].delta.tool_calls is None

    assert final_chunk.choices[0].finish_reason == "stop"
    assert final_chunk.choices[0].delta.content is None
    # Usage should appear on the final chunk so include_usage stream
    # consumers find it where they expect.
    assert final_chunk.usage is not None
    assert final_chunk.usage.prompt_tokens == 2
    assert final_chunk.usage.completion_tokens == 4


def test_chat_completions_stream_close_is_safe():
    adapter = ClaudeCliAdapter()
    payload = {"type": "result", "result": "ok", "is_error": False, "session_id": "x"}
    with patch.object(claude_cli_adapter.subprocess, "run",
                      return_value=_mock_completed(payload)):
        stream = adapter.chat.completions.create(
            model="haiku",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    # close() must not raise even without consuming the stream.
    stream.close()


# --- live test, opt-in only ---


@pytest.mark.skipif(
    "HERMES_RUN_LIVE_CLAUDE_CLI" not in os.environ,
    reason="Set HERMES_RUN_LIVE_CLAUDE_CLI=1 to run against the real claude CLI",
)
def test_live_round_trip():
    adapter = ClaudeCliAdapter(timeout=60)
    out = adapter.complete(
        {
            "model": "claude-haiku-4-5",
            "messages": [{"role": "user", "content": "Reply with only 'pong'."}],
        }
    )
    text = out["choices"][0]["message"]["content"].strip().lower()
    assert "pong" in text
