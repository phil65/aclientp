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
  are the login itself and are kept.

A credential variable is one whose name ends in one of `CREDENTIAL_SUFFIXES`
(`OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `AWS_SECRET_ACCESS_KEY`, ...) or is in
`CREDENTIAL_NAMES`, and that is not a login token.
"""

import os
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


__all__ = [
    "CREDENTIAL_NAMES",
    "CREDENTIAL_SUFFIXES",
    "LOGIN_TOKEN_VARS",
    "agent_environment",
    "is_credential_var",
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


def is_login_token_var(name: str) -> bool:
    """Whether `name` carries a login (OAuth / subscription) token."""
    upper = name.upper()
    return upper in LOGIN_TOKEN_VARS or upper.endswith("_OAUTH_TOKEN")


def is_credential_var(name: str) -> bool:
    """Whether `name` is an API-key style credential variable (login tokens are not)."""
    upper = name.upper()
    if is_login_token_var(upper):
        return False
    return upper in CREDENTIAL_NAMES or upper.endswith(CREDENTIAL_SUFFIXES)


def agent_environment(
    extra: Mapping[str, str] | None = None,
    *,
    base: Mapping[str, str] | None = None,
    use_login: bool = False,
    drop: Iterable[str] = (),
) -> dict[str, str]:
    """The full environment for a local agent process (pass it as `env` when spawning).

    Args:
        extra: The agent's own variables (e.g. a registry distribution's `env` or a
            user-configured agent's); they are applied last and always win.
        base: The environment to start from (default: `os.environ`).
        use_login: Pass no credential variable, so the agent uses its own login. Login
            tokens are kept.
        drop: Names that are never passed from `base` (case-sensitive, as on POSIX; on
            Windows compared case-insensitively).

    Empty (or whitespace-only) credential variables of `base` are always left out.
    """
    source = os.environ if base is None else base
    fold = os.name == "nt"
    dropped = {name.upper() if fold else name for name in drop}
    env: dict[str, str] = {}
    for name, value in source.items():
        key = name.upper() if fold else name
        if key in dropped:
            continue
        if is_credential_var(name) and (use_login or not value.strip()):
            continue
        env[name] = value
    if extra:
        env.update(extra)
    return env
