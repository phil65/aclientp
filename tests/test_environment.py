"""`aclientp.environment`: the environment of a local agent process."""

import os

import pytest

from aclientp.environment import agent_environment, is_credential_var, is_login_token_var


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "MISTRAL_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SESSION_TOKEN",
        "GITHUB_ACCESS_TOKEN",
        "API_KEY",
        "openai_api_key",
    ],
)
def test_credential_variables(name: str) -> None:
    assert is_credential_var(name)


@pytest.mark.parametrize(
    "name",
    ["PATH", "HOME", "CLAUDE_CODE_OAUTH_TOKEN", "SOME_OAUTH_TOKEN", "KEYBOARD", "TOKENIZERS"],
)
def test_not_credential_variables(name: str) -> None:
    assert not is_credential_var(name)


def test_login_tokens() -> None:
    assert is_login_token_var("CLAUDE_CODE_OAUTH_TOKEN")
    assert is_login_token_var("X_OAUTH_TOKEN")
    assert not is_login_token_var("ANTHROPIC_API_KEY")


BASE = {
    "PATH": "/usr/bin",
    "ANTHROPIC_API_KEY": "",
    "OPENAI_API_KEY": "sk-1",
    "GEMINI_API_KEY": "  ",
    "CLAUDE_CODE_OAUTH_TOKEN": "oauth",
    "EMPTY_SETTING": "",
}


def test_empty_credentials_are_always_left_out() -> None:
    env = agent_environment(base=BASE)
    assert "ANTHROPIC_API_KEY" not in env
    assert "GEMINI_API_KEY" not in env
    assert env["OPENAI_API_KEY"] == "sk-1"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth"
    assert env["EMPTY_SETTING"] == ""  # only credentials are judged by value
    assert env["PATH"] == "/usr/bin"


def test_use_login_leaves_out_every_credential_but_keeps_login_tokens() -> None:
    env = agent_environment(base=BASE, use_login=True)
    assert "OPENAI_API_KEY" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth"
    assert env["PATH"] == "/usr/bin"


def test_drop_and_extra() -> None:
    env = agent_environment(
        {"OPENAI_API_KEY": "sk-agent", "FAST_AGENT_MODEL": "x"},
        base=BASE,
        use_login=True,
        drop=["PATH"],
    )
    assert "PATH" not in env
    assert env["OPENAI_API_KEY"] == "sk-agent"  # the agent's own config wins
    assert env["FAST_AGENT_MODEL"] == "x"


def test_default_base_is_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACLIENTP_TEST_VAR", "1")
    monkeypatch.setenv("ACLIENTP_TEST_API_KEY", "")
    env = agent_environment()
    assert env["ACLIENTP_TEST_VAR"] == "1"
    assert "ACLIENTP_TEST_API_KEY" not in env
    assert env.get("PATH") == os.environ.get("PATH")
