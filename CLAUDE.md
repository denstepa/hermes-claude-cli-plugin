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
  response. Includes `_FakeStreamIterator` that emits two chunks (content +
  `finish_reason="stop"`) so Hermes' streaming consumer is satisfied without
  a core-side patch.
* `_patches.py` — six monkey-patches: 2 dict mutations
  (`HERMES_OVERLAYS`, `PROVIDER_REGISTRY`) and 4 function/method wraps
  (`resolve_external_process_provider_credentials`, `resolve_runtime_provider`,
  `agent.auxiliary_client.resolve_provider_client`,
  `AIAgent._create_openai_client`).
* `tests/` — three files. `test_adapter.py` is self-contained (mocked
  subprocess). `test_patches.py` and `test_profile.py` need hermes-agent on
  `sys.path` and **auto-skip** when it isn't.

## The circular-import gotcha

`AIAgent._create_openai_client` lives in `run_agent`, which transitively
triggers `_discover_providers()` while still partially-initialised. Patching
it at plugin-load time silently fails the first run.

Fix: `_patches._patch_resolve_runtime_provider`'s wrapper calls
`_retry_create_openai_client_patch()` at *request* time, when `run_agent` is
fully loaded. If you touch the patch order or the wrapper, **don't remove
that retry** — three tests start failing intermittently otherwise.

## Performance flags (`adapter.py::_build_argv`)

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

If you change `_build_argv`, update `test_argv_includes_lean_mode_flags`.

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

## Future work

* Real streaming via `--input-format stream-json --output-format stream-json`.
  This replaces `_FakeStreamIterator` only — patches and adapter shape don't
  change. Speeds up perceived latency and shaves ~1.5s of CLI cold-start by
  reusing a persistent process across calls. Lifecycle is the hard part
  (reader thread, concurrent-call locking, eviction on idle).
