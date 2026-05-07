"""Verify that the claude-cli provider profile is registered through hermes' discovery.

Auto-skipped when no hermes-agent checkout is on the path — see
``conftest.py::hermes_agent_available``.
"""


def test_claude_cli_profile_registered(patched_plugin_loaded):
    from providers import get_provider_profile

    profile = get_provider_profile("claude-cli")
    assert profile is not None
    assert profile.name == "claude-cli"
    assert profile.base_url == "claude-cli://"
    assert "claude-code-cli" in profile.aliases


def test_claude_cli_aliases_resolve(patched_plugin_loaded):
    from providers import get_provider_profile

    via_alias = get_provider_profile("claude-code-cli")
    canonical = get_provider_profile("claude-cli")
    assert via_alias is canonical


def test_claude_cli_no_env_vars(patched_plugin_loaded):
    from providers import get_provider_profile

    profile = get_provider_profile("claude-cli")
    assert profile.env_vars == ()


def test_claude_cli_default_aux_model(patched_plugin_loaded):
    from providers import get_provider_profile

    profile = get_provider_profile("claude-cli")
    assert "haiku" in profile.default_aux_model.lower()


def test_claude_cli_in_provider_list(patched_plugin_loaded):
    from providers import list_providers

    names = {p.name for p in list_providers()}
    assert "claude-cli" in names
