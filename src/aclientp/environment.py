"""The environment of a local agent process.

`spawn_stdio_transport` starts agents with a trimmed environment (`default_environment()`:
PATH, HOME, ...), as the MCP reference does. Agents usually need more of the user's
environment (API keys, proxy settings, their own config variables), so clients that start
agents for a user pass `agent_environment()` as `env`.

Credential variables get special care, because an agent picks the first credential it finds
and a stray one wins over the user's login:

- an **empty** credential variable is never passed (`ANTHROPIC_API_KEY=` makes Claude's agent
  try an empty key instead of the subscription login);
- with `use_login=True` no credential variable is passed, so the agent uses its own login
  (subscription, OAuth). Login tokens (`LOGIN_TOKEN_VARS`, names ending in `_OAUTH_TOKEN`)
  are the login itself and are kept. Endpoint overrides (`*_BASE_URL`, `*_API_BASE`, e.g.
  `ANTHROPIC_BASE_URL` of a gateway) are left out too: with a login the agent talks to its
  vendor, and the login token must not go to another host.

A credential variable is one whose name ends in one of `CREDENTIAL_SUFFIXES`
(`OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `AWS_SECRET_ACCESS_KEY`, ...) or is in
`CREDENTIAL_NAMES`, and that is neither a login token nor a package-registry token
(`TOOLING_TOKEN_VARS`: `NODE_AUTH_TOKEN`, `NPM_AUTH_TOKEN`, ...; npx needs them for private
registries).

Pass the result with `spawn_stdio_transport(..., env=env, inherit_defaults=False)`: it is a
complete environment, and a name left out (`drop=["HOME"]`) must not come back from
`default_environment()`.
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
    "TOOLING_TOKEN_VARS",
    "agent_environment",
    "is_credential_var",
    "is_endpoint_var",
    "is_login_token_var",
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
)
"""Name endings of credential variables (compared upper-case)."""

CREDENTIAL_NAMES: Final[frozenset[str]] = frozenset({"API_KEY"})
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

ENDPOINT_SUFFIXES: Final[tuple[str, ...]] = ("_BASE_URL", "_API_BASE")
"""Name endings of API endpoint overrides, left out with `use_login=True`."""


def is_endpoint_var(name: str) -> bool:
    """Whether `name` overrides an API endpoint (`ANTHROPIC_BASE_URL`, `OPENAI_API_BASE`)."""
    return name.upper().endswith(ENDPOINT_SUFFIXES)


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
            user-configured agent's); they are applied last and always win (on Windows
            regardless of case: an inherited `OPENAI_API_KEY` gives way to `openai_api_key`).
        base: The environment to start from (default: `os.environ`).
        use_login: Pass no credential variable and no endpoint override, so the agent uses
            its own login with its vendor. Login tokens are kept.
        drop: Names that are never passed from `base` (case-sensitive on POSIX,
            case-insensitive on Windows).

    Empty (or whitespace-only) credential variables of `base` are always left out.
    """
    source = os.environ if base is None else base
    fold = os.name == "nt"

    def key(name: str) -> str:
        return name.upper() if fold else name

    dropped = {key(name) for name in drop}
    if extra:
        dropped |= {key(name) for name in extra}  # replaced below, in their spelling
    env: dict[str, str] = {}
    for name, value in source.items():
        if key(name) in dropped:
            continue
        if is_credential_var(name) and (use_login or not value.strip()):
            continue
        if use_login and is_endpoint_var(name):
            continue
        env[name] = value
    if extra:
        env.update(extra)
    return env
