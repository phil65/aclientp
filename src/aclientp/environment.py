"""The environment of a local agent process.

`spawn_stdio_transport` starts agents with a trimmed environment (`default_environment()`:
PATH, HOME, ...), as the MCP reference does. Agents usually need more of the user's
environment (API keys, proxy settings, their own config variables), so clients that start
agents for a user pass `agent_environment()` as `env`, with `inherit_defaults=False`: the
result is a complete environment, and a name left out (`drop=["HOME"]`) must not come back
from `default_environment()`.

Credential variables get special care, because an agent picks the first credential it finds
and a stray one wins over the user's login:

- an **empty** credential or login-token variable is never passed (`ANTHROPIC_API_KEY=`
  makes Claude's agent try an empty key instead of the subscription login);
- with `use_login=True` the agent uses its own login (subscription, OAuth) with its vendor:
  no credential variable, no provider endpoint override (`ANTHROPIC_BASE_URL` of a gateway:
  the login token must not go to another host) and no provider switch
  (`CLAUDE_CODE_USE_BEDROCK` ...) is passed. Login tokens (`LOGIN_TOKEN_VARS`, names ending
  in `_OAUTH_TOKEN`) are the login itself and are kept.

The rules (names compared upper-case):

- credential: ends in one of `CREDENTIAL_SUFFIXES` (`OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
  `AWS_SECRET_ACCESS_KEY`, ...) or is in `CREDENTIAL_NAMES`; not a login token and not a
  package-registry / tooling token (`TOOLING_TOKEN_VARS`: `NODE_AUTH_TOKEN`, ...; npx needs
  them for private registries; `GITHUB_TOKEN` / `GH_TOKEN` are not credentials either);
- provider endpoint: starts with one of `PROVIDER_PREFIXES` and ends in one of
  `ENDPOINT_SUFFIXES` (`ANTHROPIC_BASE_URL`, `OPENAI_API_BASE`, `AZURE_OPENAI_ENDPOINT`), or
  starts with `AWS_ENDPOINT_URL`; other `*_BASE_URL` variables (`PLAYWRIGHT_BASE_URL`) stay;
- provider switch: in `PROVIDER_SWITCH_VARS`.
"""

import os
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


__all__ = [
    "CREDENTIAL_NAMES",
    "CREDENTIAL_SUFFIXES",
    "ENDPOINT_SUFFIXES",
    "LOGIN_TOKEN_VARS",
    "PROVIDER_PREFIXES",
    "PROVIDER_SWITCH_VARS",
    "TOOLING_TOKEN_VARS",
    "agent_environment",
    "is_credential_var",
    "is_endpoint_var",
    "is_login_token_var",
    "is_provider_switch_var",
]

CREDENTIAL_SUFFIXES: Final[tuple[str, ...]] = (
    "_API_KEY",
    "_APIKEY",
    "_AUTH_TOKEN",
    "_ACCESS_TOKEN",
    "_SECRET_KEY",
    "_SECRET_ACCESS_KEY",
    "_ACCESS_KEY_ID",
    "_SESSION_TOKEN",
    "_BEARER_TOKEN_BEDROCK",
)
"""Name endings of credential variables."""

CREDENTIAL_NAMES: Final[frozenset[str]] = frozenset({
    "API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
})
"""Credential variables without one of the suffixes."""

LOGIN_TOKEN_VARS: Final[frozenset[str]] = frozenset({"CLAUDE_CODE_OAUTH_TOKEN"})
"""Variables that carry the user's login (subscription / OAuth), not an API key.

Names ending in `_OAUTH_TOKEN` count as login tokens too.
"""

TOOLING_TOKEN_VARS: Final[frozenset[str]] = frozenset({
    "NODE_AUTH_TOKEN",
    "NPM_AUTH_TOKEN",
    "NPM_TOKEN",
    "YARN_NPM_AUTH_TOKEN",
    "BUN_AUTH_TOKEN",
})
"""Package-registry tokens (for npx / bunx installs of an agent), not model credentials."""

PROVIDER_PREFIXES: Final[tuple[str, ...]] = (
    "ANTHROPIC_",
    "CLAUDE_",
    "OPENAI_",
    "AZURE_OPENAI_",
    "CODEX_",
    "GEMINI_",
    "GOOGLE_GEMINI_",
    "GOOGLE_GENAI_",
    "VERTEX_",
    "MISTRAL_",
    "OPENROUTER_",
    "GROQ_",
    "XAI_",
    "DEEPSEEK_",
    "BEDROCK_",
)
"""Name beginnings of model-provider variables (for the endpoint rule)."""

ENDPOINT_SUFFIXES: Final[tuple[str, ...]] = (
    "_BASE_URL",
    "_API_BASE",
    "_API_URL",
    "_ENDPOINT",
    "_ENDPOINT_URL",
)
"""Name endings of provider endpoint overrides."""

PROVIDER_SWITCH_VARS: Final[frozenset[str]] = frozenset({
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "GOOGLE_GENAI_USE_VERTEXAI",
})
"""Variables that move an agent from its vendor's login to another provider."""


def is_login_token_var(name: str) -> bool:
    """Whether `name` carries a login (OAuth / subscription) token."""
    upper = name.upper()
    return upper in LOGIN_TOKEN_VARS or upper.endswith("_OAUTH_TOKEN")


def is_credential_var(name: str) -> bool:
    """Whether `name` is an API-key style credential variable (login tokens are not)."""
    upper = name.upper()
    if is_login_token_var(upper) or upper in TOOLING_TOKEN_VARS:
        return False
    return upper in CREDENTIAL_NAMES or upper.endswith(CREDENTIAL_SUFFIXES)


def is_endpoint_var(name: str) -> bool:
    """Whether `name` overrides a model provider's endpoint (`ANTHROPIC_BASE_URL`)."""
    upper = name.upper()
    if upper.startswith("AWS_ENDPOINT_URL"):
        return True
    return upper.startswith(PROVIDER_PREFIXES) and upper.endswith(ENDPOINT_SUFFIXES)


def is_provider_switch_var(name: str) -> bool:
    """Whether `name` moves an agent to another provider (`CLAUDE_CODE_USE_BEDROCK`)."""
    return name.upper() in PROVIDER_SWITCH_VARS


def _passed(name: str, value: str, *, use_login: bool) -> bool:
    secret = is_credential_var(name) or is_login_token_var(name)
    if secret and not value.strip():
        return False
    if use_login:
        return not (
            is_credential_var(name) or is_endpoint_var(name) or is_provider_switch_var(name)
        )
    return True


def agent_environment(
    extra: Mapping[str, str] | None = None,
    *,
    base: Mapping[str, str] | None = None,
    use_login: bool = False,
    drop: Iterable[str] = (),
) -> dict[str, str]:
    """The complete environment for a local agent process.

    Pass it as ``spawn_stdio_transport(..., env=env, inherit_defaults=False)``.

    Args:
        extra: The agent's own variables (e.g. a registry distribution's `env` or a
            user-configured agent's). They replace `base`'s variables of the same name, and
            the same rules apply to them (empty secrets, `use_login`, `drop`).
        base: The environment to start from (default: `os.environ`).
        use_login: Let the agent use its own login with its vendor: pass no credential,
            provider endpoint or provider switch variable. Login tokens are kept.
        drop: Names that are never passed.

    On Windows names are compared case-insensitively (as the OS does), and the result has
    each name once (the later one wins: `extra` over `base`).
    """
    source = os.environ if base is None else base
    fold = os.name == "nt"

    def key(name: str) -> str:
        return name.upper() if fold else name

    dropped = {key(name) for name in drop}
    merged: dict[str, tuple[str, str]] = {}
    for layer in (source, extra or {}):
        for name, value in layer.items():
            merged[key(name)] = (name, value)
    return {
        name: value
        for folded, (name, value) in merged.items()
        if folded not in dropped and _passed(name, value, use_login=use_login)
    }
