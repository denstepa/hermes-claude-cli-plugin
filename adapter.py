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

import json
import logging
import os
import shutil
import subprocess
import time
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
        timeout: Any = None,
        stream: bool = False,
        **_: Any,
    ) -> Any:
        effective_timeout = self._normalize_timeout(timeout, self._timeout)
        result = self._run_claude(
            messages=messages or [],
            model=model or "",
            timeout_override=effective_timeout,
        )
        response = _result_to_namespace(result, model=model or "claude-cli")
        if stream:
            return _FakeStreamIterator(response)
        return response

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
        argv: list[str] = [self._command, "-p"]
        if model:
            argv += ["--model", model]
        argv += [
            "--output-format", "json",
            "--max-turns", "1",
            "--disallowed-tools", "*",
            # Strip everything Claude Code loads by default that an
            # API-style provider doesn't need. Without these flags a
            # single "hi" round-trips ~5s and creates a 60k-token
            # prompt cache (~$0.08); with them it's ~3s and ~$0.001.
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

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["HOME"] = os.environ.get("HOME", str(Path.home()))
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
