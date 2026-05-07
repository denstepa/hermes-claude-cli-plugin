# hermes-claude-cli-plugin

A Hermes user plugin that routes inference through the local **Claude Code CLI**
(`claude -p ...`) instead of `api.anthropic.com`.

Auth is handled by the `claude` binary itself (`~/.claude/.credentials.json`), so
your Hermes config doesn't need an Anthropic API key — your existing Claude Code
subscription billing applies.

## Why this is a plugin (not a fork)

Hermes' user-plugin discovery (`providers/__init__.py`) imports each plugin's
`__init__.py` lazily on first provider lookup. By that point hermes core is fully
loaded, so the plugin can:

1. Register a `ProviderProfile` via the public `register_provider()` API.
2. Mutate `HERMES_OVERLAYS` and `PROVIDER_REGISTRY` to add the `claude-cli` entry.
3. Wrap (monkey-patch) four dispatch functions so they handle `claude-cli` and
   delegate everything else to the original implementation.

Net result: drop this directory into `$HERMES_HOME/plugins/model-providers/` and
your Hermes treats `claude-cli` as a first-class provider — no fork, no edits to
hermes-agent.

## Install

```bash
git clone https://github.com/denstepa/hermes-claude-cli-plugin \
    "$HERMES_HOME/plugins/model-providers/claude-cli"
```

Or, if you want the plugin under a working copy outside `$HERMES_HOME`, symlink:

```bash
git clone https://github.com/denstepa/hermes-claude-cli-plugin ~/code/hermes-claude-cli-plugin
ln -s ~/code/hermes-claude-cli-plugin "$HERMES_HOME/plugins/model-providers/claude-cli"
```

Then add to your `$HERMES_HOME/config.yaml`:

```yaml
model:
  provider: claude-cli
  default: claude-haiku-4-5    # or claude-sonnet-4-5, claude-opus-4
```

Verify:

```bash
hermes -z "Reply with HERMES_OK only"
# → HERMES_OK
```

## Prerequisites

* `claude` on PATH — install with `npm install -g @anthropic-ai/claude-code`,
  then run `claude` once to log in.
* Override the binary location with `HERMES_CLAUDE_CLI_COMMAND=/path/to/claude`
  if it's not on PATH.

## What's wired up

| Hermes surface | Wiring |
|---|---|
| Provider profile (`get_provider_profile("claude-cli")`) | `register_provider()` in `__init__.py` |
| `HERMES_OVERLAYS["claude-cli"]` | dict mutation in `_patches.py` |
| `PROVIDER_REGISTRY["claude-cli"]` | dict mutation in `_patches.py` |
| `resolve_external_process_provider_credentials("claude-cli")` | function wrap |
| `resolve_runtime_provider("claude-cli")` | function wrap |
| `agent.auxiliary_client.resolve_provider_client("claude-cli")` | function wrap (auxiliary tasks: title generation, context compression) |
| `AIAgent._create_openai_client` | method wrap (main agent dispatch) |

Streaming is handled inside the adapter via a fake-stream iterator (one content
chunk + one `finish_reason="stop"` chunk). UX-wise, you see a spinner then the
full reply at once — same as the original soft-fork. Real `--output-format
stream-json` is a future improvement and replaces only the iterator; nothing
else has to change.

## Tests

The plugin ships with three test files:

```bash
cd hermes-claude-cli-plugin
pytest tests/                                # adapter + integration tests
HERMES_RUN_LIVE_CLAUDE_CLI=1 pytest tests/test_adapter.py::test_live_round_trip
```

The integration tests (`test_patches.py`, `test_profile.py`) auto-skip when no
hermes-agent checkout is on the path. Set `HERMES_AGENT_REPO=/path/to/hermes-agent`
to force-enable them, or run from inside the hermes-agent venv.

## Layout

```
hermes-claude-cli-plugin/
├── __init__.py           # entry: register profile + apply patches
├── plugin.yaml           # name/kind/version metadata
├── adapter.py            # ClaudeCliAdapter (subprocess logic + fake stream)
├── _patches.py           # the six monkey-patch helpers
├── tests/
│   ├── conftest.py       # locates hermes-agent + sets up HERMES_HOME
│   ├── test_adapter.py   # mocked-subprocess tests + opt-in live test
│   ├── test_patches.py   # asserts wraps land + delegate correctly
│   └── test_profile.py   # asserts profile registered through discovery
├── README.md
└── .gitignore
```

## Recovering when an upstream rename breaks a patch

If a future hermes-agent release renames one of the dispatch targets, the
matching wrapper logs a warning at plugin load time:

```
claude-cli plugin: resolve_runtime_provider missing on hermes_cli.runtime_provider — skipping wrap
```

Run `pytest tests/test_patches.py::test_all_patches_landed` to see exactly which
target moved. Update `_patches.py` to track the new name and re-test.
