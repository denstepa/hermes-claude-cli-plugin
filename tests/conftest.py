"""Shared test fixtures for the claude-cli plugin.

Two test groups:

* ``test_adapter.py`` — pure adapter unit tests. Self-contained: only
  needs the plugin's own ``adapter.py`` on ``sys.path``.

* ``test_patches.py`` and ``test_profile.py`` — integration tests that
  exercise the plugin against a real hermes-agent install. They auto-skip
  when no hermes-agent is on the path (so a fresh ``pytest`` run after a
  plain ``git clone`` doesn't fail noisily — only the integration tests
  do).

Discovery rules for hermes-agent:
  1. ``$HERMES_AGENT_REPO`` env var (explicit override).
  2. Sibling directory ``../hermes-agent/`` next to the plugin checkout.
  3. Already importable (e.g. user activated the venv).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


_PLUGIN_DIR = Path(__file__).resolve().parent.parent

# Make the plugin's own modules importable from tests as plain top-level
# names (``import adapter``). Inside hermes the plugin is loaded under a
# synthesized package name (``_hermes_user_provider_claude_cli``), but tests
# don't use that path — they import the source directly.
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))


def _discover_hermes_agent() -> Path | None:
    env = os.environ.get("HERMES_AGENT_REPO", "").strip()
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "run_agent.py").is_file():
            return p

    # Sibling layout: hermes-claude-cli-plugin/ alongside hermes-agent/
    sibling = _PLUGIN_DIR.parent / "hermes-agent"
    if (sibling / "run_agent.py").is_file():
        return sibling.resolve()

    # Already on sys.path?
    try:
        import run_agent  # noqa: F401

        return None  # marker: importable already, no path manipulation needed
    except ImportError:
        return None


_HERMES_AGENT_PATH = _discover_hermes_agent()


def _try_add_hermes_to_sys_path() -> bool:
    """Add hermes-agent to ``sys.path`` if a checkout was located.

    Returns True if hermes-agent symbols are now importable, False otherwise.
    """
    if _HERMES_AGENT_PATH is not None:
        path_str = str(_HERMES_AGENT_PATH)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    try:
        import providers  # noqa: F401
        import hermes_cli  # noqa: F401
        import run_agent  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def hermes_agent_available() -> bool:
    """Session-scoped fixture: True if hermes-agent core is importable.

    Tests that depend on monkey-patching hermes core skip when this is
    False rather than fail with a confusing ImportError.
    """
    return _try_add_hermes_to_sys_path()


@pytest.fixture(scope="session")
def patched_plugin_loaded(hermes_agent_available, tmp_path_factory):
    """Install the plugin into a synthetic HERMES_HOME and trigger discovery.

    Used by ``test_patches.py`` and ``test_profile.py`` — both need the
    plugin's ``__init__.py`` to actually run inside hermes' discovery
    machinery so ``register_provider()`` and ``apply_patches()`` fire in
    the same way they would in production.
    """
    if not hermes_agent_available:
        pytest.skip("hermes-agent not on sys.path — set HERMES_AGENT_REPO to enable")

    hermes_home = tmp_path_factory.mktemp("hermes_home")
    plugins_dir = hermes_home / "plugins" / "model-providers"
    plugins_dir.mkdir(parents=True)
    target = plugins_dir / "claude-cli"
    if target.exists():
        target.unlink()
    target.symlink_to(_PLUGIN_DIR)

    os.environ["HERMES_HOME"] = str(hermes_home)

    # Trigger discovery (lazy on first access)
    import providers as _providers_mod

    # Reset discovery flag so the new HERMES_HOME is rescanned.
    _providers_mod._discovered = False
    _providers_mod._discover_providers()

    # If the plugin was first imported while run_agent was still partially
    # initialised (which can happen in test-import order — pytest pulls
    # run_agent in via conftest before discovery), the AIAgent patch is
    # silently skipped. Re-apply once both modules are fully loaded so
    # tests see the final landed state.
    import _patches  # plugin's _patches importable via sys.path

    _patches.apply_patches()

    return hermes_home
