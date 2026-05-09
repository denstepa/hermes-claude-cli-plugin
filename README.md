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
| Tool catalog bridge (`tool_catalog_bridge.configure(...)`) | configures Hermes' `_invoke_tool` + tool list as the loopback executor |

The lean (no-tools) path uses a fake-stream iterator (one content chunk + one
`finish_reason="stop"` chunk). UX-wise you see a spinner then the full reply at
once.

The **tools-mode path** activates when Hermes passes a non-empty `tools=[...]`
list. It runs `claude -p` as the agentic runner (`--output-format stream-json`,
`--mcp-config <tempfile>`, `--allowedTools mcp__hermes__*`) so the model
issues real `tool_use` blocks against an in-process HTTP MCP loopback that
dispatches each call back into the calling AIAgent's `_invoke_tool`. JSONL
events stream through `_JsonlStreamIterator` and are surfaced as OpenAI-shape
chunks — Hermes' streaming consumer doesn't need to know the difference.

### Tools mode quick toggle

Tools mode is automatic — Hermes already passes `tools=` for any agentic
session. To verify it's active:

```bash
HERMES_DEBUG_LOG=1 hermes -z "Add 'milk' to my Einkaufen list"
# → look for: "MCP loopback up on 127.0.0.1:<port>"
```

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
├── __init__.py             # entry: register profile + apply patches
├── plugin.yaml             # name/kind/version metadata
├── adapter.py              # ClaudeCliAdapter (subprocess logic + fake stream
│                           #   for lean path; JSONL stream parser for tools-mode)
├── _patches.py             # monkey-patches (incl. Patch G/H bridge wiring)
├── mcp_loopback.py         # in-process HTTP MCP loopback (singleton, atexit)
├── tool_catalog_bridge.py  # OpenAI tool defs ↔ MCP tool defs translator
├── tests/
│   ├── conftest.py             # locates hermes-agent + sets up HERMES_HOME
│   ├── test_adapter.py         # lean-path subprocess tests + opt-in live test
│   ├── test_adapter_tools.py   # tools-mode opt-in live test (HERMES_RUN_LIVE_CLAUDE_CLI=1)
│   ├── test_concurrency.py     # parallel session isolation
│   ├── test_jsonl_parser.py    # canned event streams → OpenAI chunks
│   ├── test_mcp_loopback.py    # server lifecycle, auth, session store
│   ├── test_patches.py         # asserts wraps land + delegate
│   ├── test_patches_bridge.py  # Patch G/H closures
│   ├── test_profile.py         # asserts profile registered
│   └── test_tool_catalog_bridge.py  # name sanitization, schema translation, dispatch
├── README.md
└── .gitignore
```

## Troubleshooting

### `MCP loopback unavailable: the mcp package is not installed`

Tools-mode requires `mcp >= 1.27`, `uvicorn`, and `starlette`. Reinstall with:

```bash
pip install -e "$HERMES_HOME/plugins/model-providers/claude-cli"
```

If you can't install into the Hermes venv, the lean (no-tools) path keeps working
— Hermes' agent loop just won't see the model issue tool calls; you'll get
plain-text replies without skill execution.

### Tools-mode call hangs

Most likely cause: the `claude` binary is waiting for an interactive permission
prompt, but we're in headless `-p` mode. The plugin uses
`--allowedTools mcp__hermes__*` (whitelist) so this shouldn't happen — but if
you're running an older `claude` build, upgrade:

```bash
npm install -g @anthropic-ai/claude-code@latest
```

### `tool 'mcp__hermes__X' raised RuntimeError: tool dispatch attempted without a session context`

The loopback received a tool call but couldn't resolve the `x-session-key`
header back to a registered AIAgent. Causes (most → least common):

1. The session expired (10-min TTL). Restart Hermes.
2. A second Hermes session was started while the first was still in flight,
   and the env-var token-substitution clashed. Each adapter call writes a
   fresh `mcp.json` and registers its own session, so this should be safe —
   if it isn't, file a bug.
3. Your `claude` binary is too old to support `${VAR}` substitution in
   `mcp.json` headers. Upgrade.

### Test connectivity manually

If the live test fails, try the loopback directly:

```bash
python -c "
import sys; sys.path.insert(0, '<plugin-dir>')
import mcp_loopback
rt = mcp_loopback.get_runtime()
print(f'URL: {rt.base_url}')
print(f'token: {rt.owner_token}')
"
# Then in another terminal:
curl -X POST http://127.0.0.1:<port>/mcp \
    -H "Authorization: Bearer <token>" \
    -H "Content-Type: application/json" \
    -H "Accept: application/json, text/event-stream" \
    -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"x","version":"0"}}}'
```

You should get a JSON response with `serverInfo.name = hermes-claude-cli-loopback`.
A 401 means token mismatch (env var not threaded through). A 404 with `x-session-key`
means the session expired.

### Cost concerns

Tools-mode loads `--setting-sources user` which inflates the system prompt to
~70K tokens (skills + tool catalog) on the first call. With Opus 4.7 1M context,
that's ~$0.45 for a single tool round-trip. Mitigations:

* **Use a cheaper model.** Pass `--model claude-haiku-4-5` (Hermes does this for
  aux tasks already; configure your main model in `config.yaml`).
* **Reuse the session.** Cache reads cost ~12× less than cache creation. Within
  a 1h window, subsequent calls drop to ~$0.05 on Opus or ~$0.01 on Haiku.
* **Subscription billing.** All `total_cost_usd` values are API-equivalent
  estimates; with `~/.claude/.credentials.json` you pay $0 in actual money but
  burn Max-quota.

## Recovering when an upstream rename breaks a patch

If a future hermes-agent release renames one of the dispatch targets, the
matching wrapper logs a warning at plugin load time:

```
claude-cli plugin: resolve_runtime_provider missing on hermes_cli.runtime_provider — skipping wrap
```

Run `pytest tests/test_patches.py::test_all_patches_landed` to see exactly which
target moved. Update `_patches.py` to track the new name and re-test.
