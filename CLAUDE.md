# CLAUDE.md

Project-specific guidance for Claude Code working in this repo.

## What this is

A Hermes user plugin (`$HERMES_HOME/plugins/model-providers/claude-cli/`) that
makes Hermes route inference through the local `claude -p` binary instead of
`api.anthropic.com`. It is **not** a standalone library — it's loaded by
hermes-agent's plugin discovery and only makes sense in that context.

## Hard invariants (don't break these)

1. **hermes-agent stays untouched.** Loading this plugin must never produce a
   diff in the hermes-agent checkout. If you find yourself wanting to edit
   hermes-agent to make something work — back up and find a wrap/patch path.
2. **Patches are idempotent.** All wraps gate on a `_claude_cli_patched`
   attribute and skip if present. Re-running `apply_patches()` must be safe.
3. **Patches degrade, don't crash.** If an upstream symbol is missing, log a
   warning and skip — never raise. Users on a renamed/forked hermes can still
   load the plugin and see exactly which target moved.
4. **`hermes-agent` is public OSS** — confirmed 2026-05-07. It's safe to refer
   to its internal symbol names in docs/commits.

## Architecture in 30 seconds

* `__init__.py` — entry point. Hermes loads this via
  `importlib.util.spec_from_file_location` with `submodule_search_locations`,
  so relative imports (`from .adapter import ...`) only resolve through that
  path. Don't try to import this file as a plain Python module.
* `adapter.py` — `ClaudeCliAdapter`: subprocess invocation + OpenAI-shaped
  response. Two paths:
  * **Lean (no-tools)**: `_FakeStreamIterator` emits two chunks. `subprocess.run`
    with `--max-turns 1` and `--mcp-config '{"mcpServers":{}}'`. Cheap and fast.
  * **Tools-mode**: `_JsonlStreamIterator` parses `--output-format stream-json`,
    spawns `claude -p` with `--mcp-config <tempfile>` pointing at our loopback
    HTTP MCP server. Each call generates a session_key, registers a
    SessionContext (with weakref to the calling AIAgent), and the bridge routes
    `tools/call` → `agent._invoke_tool`. The branch is selected by `tools=`
    presence in `_create_chat_completion`.
* `mcp_loopback.py` — singleton in-process HTTP MCP server. `mcp.server.lowlevel.Server`
  + `StreamableHTTPSessionManager` (NOT FastMCP — FastMCP derives schemas from
  python annotations which is lossy for Hermes' OpenAI-format catalog).
  Bearer-token + `x-session-key` middleware. `_Providers` is **mutable** —
  `set_providers()` mutates in place because `_list_tools`/`_call_tool` closures
  capture the instance by reference (a value-swap bug here would let the stub
  silently shadow the real bridge).
* `tool_catalog_bridge.py` — translates Hermes OpenAI-format tool defs ↔ MCP.
  Sanitizes `skills.bring` → `mcp__hermes__skills_bring`. Reverse-map kept in
  bridge instance. `dispatch` runs Hermes' sync `_invoke_tool` off-loop via
  `loop.run_in_executor`.
* `_patches.py` — seven monkey-patches: 2 dict mutations
  (`HERMES_OVERLAYS`, `PROVIDER_REGISTRY`) and 4 function/method wraps
  (`resolve_external_process_provider_credentials`, `resolve_runtime_provider`,
  `agent.auxiliary_client.resolve_provider_client`,
  `AIAgent._create_openai_client`), plus `_patch_expose_tool_bridge` (Patch
  G/H combined: configures `tool_catalog_bridge` with closures that read the
  AIAgent through `SessionContext.agent_handle`). The Patch 6 wrap also stashes
  `weakref.ref(self)` on the adapter — that's how the tools-mode branch finds
  its calling agent.
* `tests/` — nine files. Lean-path tests + tools-mode unit tests run on every
  `pytest tests/` (no hermes-agent needed). `test_patches*.py` and
  `test_profile.py` need hermes-agent on `sys.path` and **auto-skip** when
  it isn't. `test_adapter_tools.py` has two live tests gated behind
  `HERMES_RUN_LIVE_CLAUDE_CLI=1` and `HERMES_RUN_LIVE_BRING_SMOKETEST=1`.

## The circular-import gotcha

`AIAgent._create_openai_client` lives in `run_agent`, which transitively
triggers `_discover_providers()` while still partially-initialised. Patching
it at plugin-load time silently fails the first run.

Fix: `_patches._patch_resolve_runtime_provider`'s wrapper calls
`_retry_create_openai_client_patch()` at *request* time, when `run_agent` is
fully loaded. If you touch the patch order or the wrapper, **don't remove
that retry** — three tests start failing intermittently otherwise.

## Performance flags

### Lean path (`_build_argv_no_tools`)

Stock `claude -p` loads MCP servers, skills, agents, plugins, slash-commands —
~60k tokens of system prompt and ~3s startup overhead. We strip all of that:

```
--strict-mcp-config --mcp-config '{"mcpServers":{}}'
--setting-sources ""
--disable-slash-commands
--tools ""
--no-session-persistence
--system-prompt <hermes-supplied or stub>   # NOT --append-system-prompt
```

Result: "hi" round-trip drops from ~5.4s/$0.077 to ~3s/$0.0007.

If you change `_build_argv_no_tools`, update `test_argv_includes_lean_mode_flags`.

### Tools-mode path (`_build_argv_with_tools`)

Tools-mode is the opposite trade — we *want* claude's agentic loop:

```
--output-format stream-json --verbose
--setting-sources user        # required for ~/.claude/.credentials.json
--allowedTools mcp__hermes__*  # whitelist; NO --permission-mode bypassPermissions
--strict-mcp-config --mcp-config <tempfile>
--append-system-prompt <hermes-supplied>   # if any; otherwise omit
```

**`bypassPermissions` deliberately absent.** PoC validated that the whitelist
is sufficient in headless `-p` mode and `bypassPermissions` triggers
auto-mode-classifier blocks for any agent invoking us.

Cost: a cold tools-mode call on Opus 1M is ~$0.45 (71K cache_creation tokens).
Subsequent calls in a 1h cache window drop to ~$0.05. Switching the model to
`claude-haiku-4-5` cuts that ~10×. Always pass `--model` from Hermes — never
let the default fire.

If you change `_build_argv_with_tools`, update `test_argv_with_tools_branch_has_correct_shape`.

## Tests

```bash
pytest tests/                                                    # 32 tests, fast (~0.4s)
HERMES_RUN_LIVE_CLAUDE_CLI=1 pytest tests/test_adapter.py::test_live_round_trip
```

Pytest config requires `--import-mode=importlib --confcutdir=tests` (set in
`pyproject.toml`) — these prevent pytest from collecting the plugin's
`__init__.py` as a test module and choking on its relative imports.

`tests/conftest.py` auto-discovers hermes-agent via `$HERMES_AGENT_REPO` or
sibling `../hermes-agent/`. The integration-test fixture
(`patched_plugin_loaded`) re-calls `apply_patches()` after discovery to work
around the circular-import issue described above.

## When upstream renames a symbol

Each wrap logs at plugin load:
```
claude-cli plugin: <symbol> missing on <module> — skipping wrap
```
Run `pytest tests/test_patches.py::test_all_patches_landed` to see exactly
which one. Update `_patches.py` to track the new name and add a regression
note in the commit.

## Tools-mode gotchas

* **Closure capture in `_start_runtime`.** `_list_tools`/`_call_tool` close
  over the `_Providers` instance. `set_providers` MUST mutate in place — a
  value-replace would leave the closures pointing at the stub. There's a
  comment on `_Providers` reminding why.
* **Weakref to AIAgent.** Patch 6 stashes `weakref.ref(self)` on the
  adapter. With `shared=True`, the same adapter may outlive the agent that
  created it; the tools branch checks `ref()` and falls back to no-tools if
  the agent is dead. Keep this branch — without it, `delegate_task` agents
  with shared aux clients silently OOM.
* **`SimpleNamespace` is NOT weakref-able.** Tests that need a stand-in
  AIAgent must use a real class (see `tests/test_adapter_tools.py::_FakeAgent`).
  This is also a 30-second debugging foot-gun if you forget.
* **stub catalog format.** The default loopback catalog returns
  `f"echoed: {message}"`. Don't accidentally use that string in test
  assertions — a regression that disables the bridge would pass silently.
  Use a distinct sentinel (see `FAKEAGENT_RAN:` in test_adapter_tools).

## Future work

* Persistent claude subprocess across calls (saves ~1.5s cold-start). Lifecycle
  is the hard part: reader thread, concurrent-call locking, eviction on idle.
* Real prompt-cache reuse across Hermes turns. Currently each tools-mode call
  pays ~$0.05 cache-read; a session-keyed cache could amortize.
* Vision: `claude -p` accepts image refs but we don't pass them through.
