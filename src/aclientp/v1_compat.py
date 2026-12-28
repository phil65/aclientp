"""Bidirectional ACP v1 <-> v2 JSON-RPC message adapter for byte streams.

A v2 :class:`~aclientp.v2.client.ClientSideConnection` speaks ACP v2
(``protocolVersion == 2``), while many existing agents still speak ACP v1.
:func:`wrap_v1_compat` wraps the ``(writer, reader)`` byte streams passed to
``ClientSideConnection`` and inspects the agent's ``initialize`` response:

- Real ACP v2 agents (``protocolVersion == 2`` with v2's required ``info``
  object) switch the streams to zero-overhead pass-through.
- ACP v1 agents (``protocolVersion == 1``, or v1-shaped servers that echo ``2``
  with ``agentInfo`` / ``agentCapabilities`` and no ``info``) are translated in
  place on raw JSON dicts so the v2 client sees a spec-compliant v2 connection.

v2 has no capability markers for ``session/list`` and ``session/resume`` (every v2
agent has them), so the translated ``initialize`` response carries what the v1 agent
really supports in ``_meta`` under :data:`V1_COMPAT_META_KEY`; :func:`v1_compat_info`
reads it.

The agent's version is unknown until it answers, so the ``initialize`` request carries
v1's ``clientCapabilities`` and ``clientInfo`` next to v2's ``capabilities`` and
``info`` (a v1 agent would otherwise see a client without capabilities and withhold what
a client must opt in to, such as ``token_usage`` updates). An agent that refuses the
extra fields (``-32602`` / ``-32600``) is asked again with the request as written.
"""

import asyncio
from collections import Counter, deque
from collections.abc import Iterator, Mapping
import contextlib
from dataclasses import dataclass, field
import difflib
import itertools
import re
from typing import TYPE_CHECKING, Any, Literal, TypeIs
import uuid

import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream

from aclientp._v1_common import (
    INTERNAL_ERROR as _INTERNAL_ERROR,
    METHOD_NOT_FOUND as _METHOD_NOT_FOUND,
    REQUEST_CANCELLED as _REQUEST_CANCELLED,
    V1_PROTOCOL_VERSION as _V1_PROTOCOL_VERSION,
    V2_PROTOCOL_VERSION as _V2_PROTOCOL_VERSION,
    CompatMode as _Mode,
    IdKey as _IdKey,
    JsonRecord as _JsonRecord,
    encode_frame as _encode_frame,
    id_key as _id_key,
    is_int as _is_int,
    normalize_implementation as _normalize_implementation,
    normalize_usage as _normalize_usage,
    to_capability_marker as _to_capability_marker,
    try_decode_dict as _try_decode_dict,
)


if TYPE_CHECKING:
    from aclientp.schema.v2 import InitializeResponse


V1_MODEL_CONFIG_ID = "__v1_model__"
V1_MODE_CONFIG_ID = "__v1_mode__"
CLOSE_TIMEOUT_SECONDS = 10.0
"""How long ``session/close`` waits for a v1 agent without it to end the cancelled prompt."""
V1_COMPAT_META_KEY = "aclientp/v1Compat"
"""``_meta`` key of a translated ``initialize`` response with the v1 agent's real support.

Its value: ``protocolVersion`` (the v1 agent's answer), ``agentCapabilities`` (its v1
capabilities, as sent), and ``load``, ``resume``, ``list``, ``close`` (booleans: whether
the agent advertised v1 ``loadSession`` and ``sessionCapabilities.resume`` / ``list`` /
``close``). Only present when :func:`wrap_v1_compat` translates a v1 agent.
"""


@dataclass(frozen=True, slots=True)
class V1CompatInfo:
    """What an ACP v1 agent behind :func:`wrap_v1_compat` really supports.

    v2 assumes ``session/list``, ``session/resume`` and ``session/close`` for every
    agent; behind the bridge they depend on the v1 agent:

    - ``session/resume`` without ``replayFrom`` uses v1 ``session/resume``, else v1
      ``session/load`` with its history replay dropped; with ``replayFrom`` it uses
      ``session/load`` (history replayed), else ``session/resume`` (no history). With
      neither the bridge answers ``-32601`` (method not found).
    - ``session/list`` without v1 ``list`` is answered ``-32601``.
    - ``session/close`` without v1 ``close`` is answered with an empty result (nothing to
      close on the agent). A running prompt is cancelled first (v1 ``session/cancel``), and
      later updates of the session are dropped until it is resumed or prompted again.
    """

    protocol_version: int
    """``protocolVersion`` of the agent's ``initialize`` answer (``1``, or ``2`` from a
    v1-shaped agent)."""

    agent_capabilities: Mapping[str, Any]
    """The agent's v1 ``agentCapabilities``, as sent."""

    supports_load: bool
    """v1 ``loadSession``: ``session/resume`` with ``replayFrom`` replays the history."""

    supports_resume: bool
    """v1 ``sessionCapabilities.resume``."""

    supports_list: bool
    """v1 ``sessionCapabilities.list``: ``session/list`` works."""

    supports_close: bool
    """v1 ``sessionCapabilities.close``: ``session/close`` reaches the agent."""

    @property
    def can_resume(self) -> bool:
        """Whether ``session/resume`` works at all (v1 ``session/load`` or ``session/resume``)."""
        return self.supports_load or self.supports_resume

    def to_meta(self) -> dict[str, Any]:
        """The JSON value stored under :data:`V1_COMPAT_META_KEY`."""
        return {
            "protocolVersion": self.protocol_version,
            "agentCapabilities": dict(self.agent_capabilities),
            "load": self.supports_load,
            "resume": self.supports_resume,
            "list": self.supports_list,
            "close": self.supports_close,
        }


def v1_compat_info(init: InitializeResponse | Mapping[str, Any]) -> V1CompatInfo | None:
    """What the ACP v1 agent behind :func:`wrap_v1_compat` really supports.

    Args:
        init: The ``initialize`` response: a v2
            :class:`~aclientp.schema.v2.InitializeResponse` or its JSON ``result`` dict.

    Returns:
        The v1 agent's support, or ``None`` when the agent speaks v2 natively (or the
        response did not go through :func:`wrap_v1_compat`).
    """
    meta = init.get("_meta") if isinstance(init, Mapping) else init.field_meta
    if not isinstance(meta, Mapping):
        return None
    raw = meta.get(V1_COMPAT_META_KEY)
    if not isinstance(raw, Mapping):
        return None
    version = raw.get("protocolVersion")
    caps = raw.get("agentCapabilities")
    return V1CompatInfo(
        protocol_version=version if _is_int(version) else _V1_PROTOCOL_VERSION,
        agent_capabilities=caps if isinstance(caps, Mapping) else {},
        supports_load=raw.get("load") is True,
        supports_resume=raw.get("resume") is True,
        supports_list=raw.get("list") is True,
        supports_close=raw.get("close") is True,
    )


@dataclass(frozen=True, slots=True)
class _InFlightInitialize:
    without_v1_fields: _JsonRecord | None = None
    """The request as the client wrote it, to ask again if the agent refuses the v1 fields."""


@dataclass(frozen=True, slots=True)
class _InFlightSessionNew:
    pass


@dataclass(frozen=True, slots=True)
class _InFlightSessionResume:
    session_id: str
    suppress_updates: bool = False
    replay: bool = False


@dataclass(frozen=True, slots=True)
class _InFlightSessionFork:
    pass


@dataclass(frozen=True, slots=True)
class _InFlightSetConfigOption:
    session_id: str
    config_id: str
    value: Any
    translated_from: Literal["model", "mode"] | None = None


@dataclass(frozen=True, slots=True)
class _InFlightPrompt:
    session_id: str
    turn_seq: int


@dataclass(frozen=True, slots=True)
class _InFlightAbandoned:
    """A prompt whose session was closed without waiting any longer for its end."""


@dataclass(frozen=True, slots=True)
class _InFlightSessionEnd:
    """A ``session/close`` or ``session/delete`` that the agent answers."""

    session_id: str
    deleted: bool


type _InFlightRequest = (
    _InFlightInitialize
    | _InFlightSessionNew
    | _InFlightSessionResume
    | _InFlightSessionFork
    | _InFlightSetConfigOption
    | _InFlightPrompt
    | _InFlightAbandoned
    | _InFlightSessionEnd
)


@dataclass(slots=True)
class _SessionState:
    config_options: list[_JsonRecord] = field(default_factory=list)
    active_prompt_key: _IdKey | None = None
    message_seq: int = 0
    """Number of the last message whose ``messageId`` the bridge made up."""
    open_message_kind: str | None = None
    """The kind of chunk that continues that message (``None``: any chunk starts a new one)."""
    suppress_updates_count: int = 0
    close_requests: list[Any] = field(default_factory=list)
    """IDs of ``session/close`` requests that wait for the end of the cancelled prompt."""
    close_timer: asyncio.TimerHandle | None = None
    closed: bool = False
    """Closed by the bridge: the agent, which cannot close it, may still send updates."""
    token_usage_seen: bool = False
    """The agent sent ``token_usage`` since the last turn ended: the turn's tokens are
    reported, so the prompt response's ``usage`` (the same tokens) is not passed on."""
    prompt_keys: dict[str, str] = field(default_factory=dict)
    """``messageId`` of each prompt by its ``idempotencyKey``, which v1 does not have."""
    setup_available_commands: list[_JsonRecord] | None = None
    setup_config_options: list[_JsonRecord] | None = None
    suppressed_session_info: _JsonRecord | None = None
    suppressed_usage: _JsonRecord | None = None

    def clear_setup_state(self) -> None:
        self.setup_available_commands = None
        self.setup_config_options = None
        self.suppressed_session_info = None
        self.suppressed_usage = None


def format_rpc_error_detail(message: str, data: object = None) -> str:
    """Extract a concise human-readable message from a JSON-RPC error object.

    Args:
        message: Base JSON-RPC error message.
        data: Optional JSON-RPC error ``data`` payload.

    Returns:
        Combined message including string detail from ``data`` when present.
    """
    base = message.strip() or "Agent error"
    detail: str | None = None
    if isinstance(data, str) and data.strip():
        detail = data.strip()
    elif isinstance(data, dict):
        for key in ("details", "message", "error"):
            candidate = data.get(key)
            if isinstance(candidate, str) and candidate.strip():
                detail = candidate.strip()
                break
    if not detail or detail == base:
        return base
    return detail if base in detail else f"{base}: {detail}"


def is_v1_initialize_result(result: object) -> TypeIs[dict[str, Any]]:
    """Return True when an ``initialize`` result came from an ACP v1 agent.

    Recognizes both standard v1 responses (``protocolVersion == 1``) and
    v1-shaped servers that echo ``protocolVersion == 2`` while returning v1's
    ``agentInfo`` / ``agentCapabilities`` instead of v2's required ``info``.

    Args:
        result: Raw JSON ``result`` field from an ``initialize`` response.

    Returns:
        ``True`` if ``result`` should be translated as an ACP v1 agent response.
    """
    if not isinstance(result, dict):
        return False
    version = result.get("protocolVersion")
    if not _is_int(version):
        return False
    if version == _V1_PROTOCOL_VERSION:
        return True
    return (
        version == _V2_PROTOCOL_VERSION
        and not isinstance(result.get("info"), dict)
        and (
            isinstance(result.get("agentInfo"), dict)
            or isinstance(result.get("agentCapabilities"), dict)
        )
    )


def _has_antigravity_system_prompt_append(agent_capabilities: object) -> bool:
    if not isinstance(agent_capabilities, dict):
        return False
    meta = agent_capabilities.get("_meta")
    if not isinstance(meta, dict):
        return False
    ag = meta.get("antigravity")
    if not isinstance(ag, dict):
        return False
    sp = ag.get("systemPrompt")
    return isinstance(sp, dict) and sp.get("append") is True


def _normalize_prompt_capabilities(raw: object) -> _JsonRecord | None:
    if not isinstance(raw, dict):
        return None
    out: _JsonRecord = {}
    for key in ("image", "audio", "embeddedContext", "skill"):
        if (marker := _to_capability_marker(raw.get(key))) is not None:
            out[key] = marker
    if isinstance(meta := raw.get("_meta"), dict):
        out["_meta"] = meta
    return out or None


def _capability_markers(raw: object, keys: tuple[str, ...]) -> _JsonRecord | None:
    """A capability object of the same shape in v1 and v2, with the markers of ``keys``."""
    if not isinstance(raw, dict):
        return None
    out: _JsonRecord = {}
    for key in keys:
        if (marker := _to_capability_marker(raw.get(key))) is not None:
            out[key] = marker
    if isinstance(meta := raw.get("_meta"), dict):
        out["_meta"] = meta
    return out


def _to_v1_client_capabilities(capabilities: object) -> _JsonRecord:
    """Map a v2 client's ``initialize`` ``capabilities`` to v1 ``clientCapabilities``.

    - ``elicitation`` (``form``, ``url``) and ``session.promptSuggestions`` have the same
      shape in v1; v2's ``auth.terminal`` marker is v1's ``auth.terminal: true``.
    - What v2 has without a capability, and what reaches a v2 client in v2's shape, is
      always advertised: ``session.tokenUsage`` (``token_usage``), ``session.notices``
      (``notice``), ``session.compaction`` (``compaction_update`` and
      ``compaction_summary_chunk``, passed on as they are: v1's are valid in v2),
      ``session.configOptions.boolean`` and ``plan`` (``plan_update`` /
      ``plan_removed``).
    - ``fs`` and ``terminal`` (the client's file system and terminal methods) do not
      exist in v2: always ``false``.
    - Left out: ``session.commands`` (no v1 counterpart), and v1's ``session.cursors``,
      ``session.rewind`` and ``subagents`` (not translated).
    """
    caps = capabilities if isinstance(capabilities, dict) else {}
    out: _JsonRecord = {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
        "plan": {},
    }
    if isinstance(auth := caps.get("auth"), dict):
        v1_auth: _JsonRecord = {"terminal": _to_capability_marker(auth.get("terminal")) is not None}
        if isinstance(auth_meta := auth.get("_meta"), dict):
            v1_auth["_meta"] = auth_meta
        out["auth"] = v1_auth
    if (elicitation := _capability_markers(caps.get("elicitation"), ("form", "url"))) is not None:
        out["elicitation"] = elicitation
    session: _JsonRecord = {
        "tokenUsage": {},
        "notices": {},
        "compaction": {},
        "configOptions": {"boolean": {}},
    }
    if isinstance(raw_session := caps.get("session"), dict):
        suggestions = _capability_markers(
            raw_session.get("promptSuggestions"), ("image", "audio", "embeddedContext")
        )
        if suggestions is not None:
            session["promptSuggestions"] = suggestions
        if isinstance(session_meta := raw_session.get("_meta"), dict):
            session["_meta"] = session_meta
    out["session"] = session
    if isinstance(meta := caps.get("_meta"), dict):
        out["_meta"] = meta
    return out


def _with_v1_initialize_params(params: _JsonRecord) -> _JsonRecord:
    """``initialize`` params that both versions understand.

    The agent's version is unknown until it answers, so v1's ``clientCapabilities`` and
    ``clientInfo`` go along with v2's ``capabilities`` and ``info``: a v2 agent ignores
    fields it does not know, a v1 agent reads only its own.
    """
    out = dict(params)
    if "clientCapabilities" not in params:
        out["clientCapabilities"] = _to_v1_client_capabilities(params.get("capabilities"))
    if "clientInfo" not in params and isinstance(info := params.get("info"), dict):
        out["clientInfo"] = info
    return out


def _normalize_mcp_capabilities(raw: object) -> _JsonRecord | None:
    if not isinstance(raw, dict):
        return None
    out: _JsonRecord = {}
    for key in ("stdio", "http", "acp"):
        if (marker := _to_capability_marker(raw.get(key))) is not None:
            out[key] = marker
    if isinstance(meta := raw.get("_meta"), dict):
        out["_meta"] = meta
    return out or None


def _normalize_initialize_result(
    result: _JsonRecord,
    *,
    antigravity_system_prompt: bool,
) -> _JsonRecord:
    raw_agent_caps = result.get("agentCapabilities")
    raw_caps = result.get("capabilities")
    caps: _JsonRecord = (
        raw_agent_caps
        if isinstance(raw_agent_caps, dict)
        else raw_caps
        if isinstance(raw_caps, dict)
        else {}
    )
    raw_session_caps = caps.get("sessionCapabilities")
    raw_session_caps_snake = caps.get("session_capabilities")
    session_caps: _JsonRecord = (
        raw_session_caps
        if isinstance(raw_session_caps, dict)
        else raw_session_caps_snake
        if isinstance(raw_session_caps_snake, dict)
        else {}
    )
    prompt_src = caps.get("promptCapabilities")
    if prompt_src is None:
        prompt_src = caps.get("prompt_capabilities")
    prompt_caps = _normalize_prompt_capabilities(prompt_src)

    mcp_src = caps.get("mcpCapabilities")
    if mcp_src is None:
        mcp_src = caps.get("mcp_capabilities")
    mcp_caps = _normalize_mcp_capabilities(mcp_src)

    system_prompt_cap: _JsonRecord | None = (
        session_caps["systemPrompt"]
        if isinstance(session_caps.get("systemPrompt"), dict)
        else {}
        if antigravity_system_prompt
        else None
    )

    session: _JsonRecord = {}
    if prompt_caps is not None:
        session["prompt"] = prompt_caps
    if mcp_caps is not None:
        session["mcp"] = mcp_caps
    for key in (
        "fork",
        "delete",
        "archive",
        "status",
        "options",
        "title",
        "additionalDirectories",
    ):
        if isinstance(val := session_caps.get(key), dict):
            session[key] = val
    if system_prompt_cap is not None:
        session["systemPrompt"] = system_prompt_cap

    capabilities: _JsonRecord = {"session": session}
    if isinstance(raw_auth_caps := caps.get("auth"), dict) and isinstance(
        status_cap := raw_auth_caps.get("status"), dict
    ):
        capabilities["auth"] = {"status": status_cap}
    if isinstance(quota_cap := caps.get("quota"), dict):
        capabilities["quota"] = quota_cap
    if isinstance(caps_meta := caps.get("_meta"), dict):
        capabilities["_meta"] = caps_meta

    auth_methods: list[_JsonRecord] | None = None
    if isinstance(raw_auth := result.get("authMethods"), list):
        auth_methods = []
        for method in raw_auth:
            if not isinstance(method, dict):
                continue
            raw_mid = method.get("methodId")
            raw_id = method.get("id")
            method_id = (
                raw_mid
                if isinstance(raw_mid, str)
                else raw_id
                if isinstance(raw_id, str)
                else "default"
            )
            raw_name = method.get("name")
            name = raw_name if isinstance(raw_name, str) and raw_name else method_id
            method_type = "terminal" if method.get("type") == "terminal" else "agent"
            entry: _JsonRecord = {
                "type": method_type,
                "methodId": method_id,
                "name": name,
            }
            if isinstance(desc := method.get("description"), str):
                entry["description"] = desc
            if isinstance(m_meta := method.get("_meta"), dict):
                entry["_meta"] = m_meta
            if method_type == "terminal":
                if isinstance(raw_args := method.get("args"), list):
                    entry["args"] = [arg for arg in raw_args if isinstance(arg, str)]
                if isinstance(raw_env := method.get("env"), dict):
                    entry["env"] = [
                        {"name": key, "value": value}
                        for key, value in raw_env.items()
                        if isinstance(value, str)
                    ]
            auth_methods.append(entry)

    info_src = result.get("info")
    if info_src is None:
        info_src = result.get("agentInfo")
    out: _JsonRecord = {
        "protocolVersion": 2,
        "info": _normalize_implementation(info_src),
        "capabilities": capabilities,
    }
    if auth_methods is not None:
        out["authMethods"] = auth_methods
    if isinstance(res_meta := result.get("_meta"), dict):
        out["_meta"] = res_meta
    return out


def _normalize_select_options(options: object) -> list[_JsonRecord] | None:
    if not isinstance(options, list) or not options:
        return None
    normalized: list[_JsonRecord] = []
    for entry in options:
        if not isinstance(entry, dict):
            continue
        if isinstance(raw_sub := entry.get("options"), list):
            group_id = "group"
            for key in ("groupId", "group", "id", "name"):
                if isinstance(candidate := entry.get(key), str):
                    group_id = candidate
                    break
            sub_options: list[_JsonRecord] = []
            for opt in raw_sub:
                if not isinstance(opt, dict):
                    continue
                val = opt.get("value")
                name = opt.get("name")
                if isinstance(val, str) and isinstance(name, str):
                    sub_item: _JsonRecord = {"value": val, "name": name}
                    if isinstance(desc := opt.get("description"), str):
                        sub_item["description"] = desc
                    sub_options.append(sub_item)
            raw_gname = entry.get("name")
            normalized.append({
                "groupId": group_id,
                "name": raw_gname if isinstance(raw_gname, str) else group_id,
                "options": sub_options,
            })
        elif isinstance(val := entry.get("value"), str):
            raw_oname = entry.get("name")
            item: _JsonRecord = {
                "value": val,
                "name": raw_oname if isinstance(raw_oname, str) else val,
            }
            if isinstance(desc := entry.get("description"), str):
                item["description"] = desc
            normalized.append(item)
    return normalized or None


def _normalize_config_options(raw: object) -> list[_JsonRecord]:
    if not isinstance(raw, list):
        return []
    result: list[_JsonRecord] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        raw_cid = entry.get("configId")
        raw_id = entry.get("id")
        config_id = (
            raw_cid if isinstance(raw_cid, str) else raw_id if isinstance(raw_id, str) else None
        )
        if not config_id:
            continue
        raw_name = entry.get("name")
        base: _JsonRecord = {
            "configId": config_id,
            "name": raw_name if isinstance(raw_name, str) else config_id,
        }
        if isinstance(desc := entry.get("description"), str):
            base["description"] = desc
        if isinstance(cat := entry.get("category"), str):
            base["category"] = cat
        if isinstance(meta := entry.get("_meta"), dict):
            base["_meta"] = meta

        entry_type = entry.get("type")
        current_value = entry.get("currentValue")
        if entry_type == "boolean" and isinstance(current_value, bool):
            result.append({**base, "type": "boolean", "currentValue": current_value})
        elif entry_type in ("select", None) and isinstance(current_value, str):
            options = _normalize_select_options(entry.get("options"))
            if options is not None:
                result.append({
                    **base,
                    "type": "select",
                    "currentValue": current_value,
                    "options": options,
                })
    return result


def _normalize_session_config_options(result: _JsonRecord) -> list[_JsonRecord]:
    """Combine native v1 ``configOptions`` with synthetic model/mode options."""
    options = _normalize_config_options(result.get("configOptions"))

    has_model = any(opt.get("category") == "model" for opt in options)
    raw_models = result.get("models")
    if (
        not has_model
        and isinstance(raw_models, dict)
        and isinstance(avail_models := raw_models.get("availableModels"), list)
    ):
        choices: list[_JsonRecord] = []
        for model in avail_models:
            if not isinstance(model, dict) or not isinstance(mid := model.get("modelId"), str):
                continue
            raw_mname = model.get("name")
            choice: _JsonRecord = {
                "value": mid,
                "name": raw_mname if isinstance(raw_mname, str) and raw_mname else mid,
            }
            if isinstance(desc := model.get("description"), str):
                choice["description"] = desc
            choices.append(choice)
        if choices:
            raw_cur = raw_models.get("currentModelId")
            current_value = raw_cur if isinstance(raw_cur, str) else choices[0]["value"]
            options.append({
                "configId": V1_MODEL_CONFIG_ID,
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": current_value,
                "options": choices,
            })

    has_mode = any(opt.get("category") == "mode" for opt in options)
    raw_modes = result.get("modes")
    if (
        not has_mode
        and isinstance(raw_modes, dict)
        and isinstance(avail_modes := raw_modes.get("availableModes"), list)
    ):
        choices = []
        for mode in avail_modes:
            if not isinstance(mode, dict) or not isinstance(mid := mode.get("id"), str):
                continue
            raw_mname = mode.get("name")
            choice = {
                "value": mid,
                "name": raw_mname if isinstance(raw_mname, str) and raw_mname else mid,
            }
            if isinstance(desc := mode.get("description"), str):
                choice["description"] = desc
            choices.append(choice)
        if choices:
            raw_cur = raw_modes.get("currentModeId")
            current_value = raw_cur if isinstance(raw_cur, str) else choices[0]["value"]
            options.append({
                "configId": V1_MODE_CONFIG_ID,
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": current_value,
                "options": choices,
            })

    return options


def _normalize_available_commands(raw: object) -> list[_JsonRecord] | None:
    if not isinstance(raw, list):
        return None
    out: list[_JsonRecord] = []
    for cmd in raw:
        if not isinstance(cmd, dict):
            continue
        if not isinstance(cmd.get("name"), str) or not isinstance(cmd.get("description"), str):
            continue
        raw_type = cmd.get("type")
        cmd_type = raw_type if isinstance(raw_type, str) else "command"
        inp: _JsonRecord | None = None
        if isinstance(raw_input := cmd.get("input"), dict):
            if isinstance(raw_input.get("type"), str):
                inp = raw_input
            elif isinstance(hint := raw_input.get("hint"), str):
                inp = {"type": "text", "hint": hint}
        item: _JsonRecord = {**cmd, "type": cmd_type}
        if inp is not None:
            item["input"] = inp
        out.append(item)
    return out


_GIT_QUOTED_CHARS = re.compile(r'[\x00-\x1f\x7f"\\]')
_GIT_ESCAPES = dict(zip('\a\b\t\n\v\f\r"\\', 'abtnvfr"\\', strict=True))


def _git_path(path: str) -> str:
    """``path`` as git writes it: in quotes if it has a quote, backslash or control character."""

    def escape(match: re.Match[str]) -> str:
        char = match[0]
        return f"\\{_GIT_ESCAPES.get(char) or format(ord(char), '03o')}"

    quoted = _GIT_QUOTED_CHARS.sub(escape, path)
    return path if quoted == path else f'"{quoted}"'


_MAX_DIFF_STEPS = 3_000_000
"""How many pairs of lines a diff may compare: a few tenths of a second."""
_MAX_SEARCH_STEPS = 1_000
"""How many of them one search for the longest equal part may take."""


class _BoundedMatcher(difflib.SequenceMatcher[str]):
    """`difflib.SequenceMatcher` in bounded time, for the event loop.

    With changes all over a file, its work grows with the square of the lines: more than ten
    seconds for 20,000. So a long part is split at a line that both sides have once, and after
    ``_MAX_DIFF_STEPS`` whatever is left counts as changed.
    """

    def __init__(self, old: list[str], new: list[str]) -> None:
        super().__init__(None, old, new)
        self.old, self.new = old, new
        places = {line: at for at, line in enumerate(new)}
        in_old, in_new = Counter(old), Counter(new)
        self.once = [places[x] if in_old[x] == in_new[x] == 1 else -1 for x in old]
        self.steps_left = _MAX_DIFF_STEPS
        # Each line is compared with every equal one, unless it is very common (`autojunk`)
        common = len(new) // 100 + 1 if len(new) >= 200 else len(new)  # noqa: PLR2004
        steps = (1 + (in_new[line] if in_new[line] <= common else 0) for line in old)
        self.steps_before = list(itertools.accumulate(steps, initial=0))

    def find_longest_match(
        self, alo: int = 0, ahi: int | None = None, blo: int = 0, bhi: int | None = None
    ) -> difflib.Match:
        old, new = self.old, self.new
        ahi = len(old) if ahi is None else ahi
        bhi = len(new) if bhi is None else bhi
        # What both begin or end with costs next to nothing, and most edits change one place
        size, most = 0, min(ahi - alo, bhi - blo)
        while size < most and old[alo + size] == new[blo + size]:
            size += 1
        if size:
            return difflib.Match(alo, blo, size)
        while size < most and old[ahi - size - 1] == new[bhi - size - 1]:
            size += 1
        if size:
            return difflib.Match(ahi - size, bhi - size, size)
        steps = self.steps_before[ahi] - self.steps_before[alo]
        if steps > _MAX_SEARCH_STEPS:
            middle = (alo + ahi) // 2
            for at in itertools.chain(range(middle, ahi), range(alo, middle)):
                if blo <= self.once[at] < bhi:
                    return difflib.Match(at, self.once[at], 1)
        self.steps_left -= steps
        if self.steps_left < 0:
            return difflib.Match(alo, blo, 0)
        return super().find_longest_match(alo, ahi, blo, bhi)


def _hunk_range(start: int, stop: int) -> str:
    length = stop - start
    if length == 1:
        return str(start + 1)
    return f"{start + 1 if length else start},{length}"


def _diff_hunks(old: list[str], new: list[str]) -> Iterator[str]:
    """The lines of `difflib.unified_diff` without the names of the files, in bounded time."""
    for group in _BoundedMatcher(old, new).get_grouped_opcodes():
        (_, i1, _, j1, _), (_, _, i2, _, j2) = group[0], group[-1]
        yield f"@@ -{_hunk_range(i1, i2)} +{_hunk_range(j1, j2)} @@\n"
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                yield from (f" {line}" for line in old[i1:i2])
            else:
                yield from (f"-{line}" for line in old[i1:i2])
                yield from (f"+{line}" for line in new[j1:j2])


def _git_patch(path: str, old_text: str | None, new_text: str) -> str | None:
    """The change of one file in v2's ``git_patch`` format (``None``: nothing changed).

    ``old_text`` is ``None`` for a new file. Unlike git's, the paths are absolute and have
    no ``a/`` and ``b/`` prefix.
    """
    if old_text == new_text:
        return None
    name = _git_path(path)
    header = f"diff --git {name} {name}\n"
    if old_text is None:
        header += "new file mode 100644\n"
    if not (old_text or new_text):  # An empty file has no hunks
        return header
    if " " in path:
        name += "\t"  # As git does: it ends the path
    header += f"--- {'/dev/null' if old_text is None else name}\n+++ {name}\n"
    hunks = _diff_hunks(
        # Not splitlines(): it also splits at characters that git keeps in the line
        re.findall(r"[^\n]*\n|[^\n]+", old_text or ""),
        re.findall(r"[^\n]*\n|[^\n]+", new_text),
    )
    return header + "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in hunks
    )


def _normalize_tool_call_content(content: object) -> Any:
    if not isinstance(content, list):
        return content
    normalized: list[Any] = []
    for item in content:
        if (
            isinstance(item, dict)
            and item.get("type") == "diff"
            and not isinstance(item.get("changes"), list)
            and isinstance(path := item.get("path"), str)
        ):
            old_text, new_text = item.get("oldText"), item.get("newText")
            diff: _JsonRecord = {
                "type": "diff",
                "changes": [{"operation": "add" if old_text is None else "modify", "path": path}],
            }
            if (
                isinstance(new_text, str)
                and isinstance(old_text, str | None)
                and (patch := _git_patch(path, old_text, new_text)) is not None
            ):
                diff["patch"] = {"format": "git_patch", "text": patch}
            normalized.append(diff)
        else:
            normalized.append(item)
    return normalized


def _extract_system_prompt_text(system_prompt: _JsonRecord) -> str:
    content = system_prompt.get("content")
    if not isinstance(content, list):
        return ""
    parts = [
        text
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(text := block.get("text"), str)
        and text
    ]
    return "\n\n".join(parts)


def _rewrite_session_setup_params_for_v1(
    params: _JsonRecord,
    *,
    native_system_prompt: bool,
    antigravity_system_prompt: bool,
    require_mcp_servers: bool = False,
) -> _JsonRecord:
    out: _JsonRecord = dict(params)

    if isinstance(raw_servers := out.get("mcpServers"), list):
        rewritten: list[Any] = []
        for entry in raw_servers:
            if isinstance(entry, dict) and entry.get("type") == "stdio":
                rest = {k: v for k, v in entry.items() if k != "type"}
                rest["args"] = rest["args"] if isinstance(rest.get("args"), list) else []
                rest["env"] = rest["env"] if isinstance(rest.get("env"), list) else []
                rewritten.append(rest)
            elif isinstance(entry, dict) and entry.get("type") in ("http", "sse"):
                headers = entry["headers"] if isinstance(entry.get("headers"), list) else []
                rewritten.append({**entry, "headers": headers})
            else:
                rewritten.append(entry)
        out["mcpServers"] = rewritten
    elif require_mcp_servers and out.get("mcpServers") is None:
        out["mcpServers"] = []

    if isinstance(raw_sp := out.get("systemPrompt"), dict) and not native_system_prompt:
        out.pop("systemPrompt", None)
        if antigravity_system_prompt and (text := _extract_system_prompt_text(raw_sp)):
            existing_meta = out.get("_meta")
            meta_copy = dict(existing_meta) if isinstance(existing_meta, dict) else {}
            existing_ag = meta_copy.get("antigravity")
            ag_copy = dict(existing_ag) if isinstance(existing_ag, dict) else {}
            ag_copy["systemPrompt"] = {"append": text}
            meta_copy["antigravity"] = ag_copy
            out["_meta"] = meta_copy

    return out


def _preserve_synthetic_options(
    normalized: list[_JsonRecord],
    previous: list[_JsonRecord],
) -> list[_JsonRecord]:
    has_model = any(opt.get("category") == "model" for opt in normalized)
    has_mode = any(opt.get("category") == "mode" for opt in normalized)
    synthetic = [
        opt
        for opt in previous
        if (opt.get("configId") == V1_MODEL_CONFIG_ID and not has_model)
        or (opt.get("configId") == V1_MODE_CONFIG_ID and not has_mode)
    ]
    return [*normalized, *synthetic]


class _V1CompatBridge:
    """Shared protocol state and bidirectional translator between writer and reader."""

    def __init__(self) -> None:
        self.mode: _Mode = "pending"
        self.supports_load = False
        self.supports_resume = False
        self.supports_list = False
        self.supports_close = False
        self.supports_logout = False
        self.native_system_prompt = False
        self.antigravity_system_prompt = False
        self.message_id_prefix = f"v1-{uuid.uuid4().hex[:8]}"
        """For made-up message IDs: a session outlives the connection, and its IDs stay unique."""
        self.prompt_seq = 0
        self.in_flight: dict[_IdKey, _InFlightRequest] = {}
        self.sessions: dict[str, _SessionState] = {}
        self.pending_permissions: dict[_IdKey, tuple[Any, str]] = {}
        """Unanswered ``session/request_permission`` requests of the agent: id, session."""
        self.to_client: deque[bytes] = deque()
        self.to_agent: deque[tuple[bytes, _IdKey, bytes]] = deque()
        """Requests the bridge itself sends to the agent (the reader sends them): the
        frame, its request id, and the frame the client gets if it cannot be sent."""
        self._to_client_event: asyncio.Event | None = None

    def ensure_event(self) -> asyncio.Event:
        if self._to_client_event is None:
            self._to_client_event = asyncio.Event()
        return self._to_client_event

    def enqueue_bytes(self, data: bytes) -> None:
        self.to_client.append(data)
        if self._to_client_event is not None:
            self._to_client_event.set()

    def enqueue_message(self, message: _JsonRecord) -> None:
        self.enqueue_bytes(_encode_frame(message))

    def _get_session(self, session_id: str) -> _SessionState:
        state = self.sessions.get(session_id)
        if state is None:
            state = _SessionState()
            self.sessions[session_id] = state
        return state

    # --- Outgoing (client -> agent) --------------------------------------------------

    def handle_outgoing(self, msg: _JsonRecord) -> _JsonRecord | None:
        """Translate one outgoing message; returns ``None`` if answered locally."""
        if self.mode == "v2":
            return msg

        has_id = "id" in msg
        method = msg.get("method")
        key = _id_key(msg.get("id")) if has_id else None

        if self.mode == "pending":
            if key is not None and method == "initialize":
                if isinstance(params := msg.get("params"), dict):
                    self.in_flight[key] = _InFlightInitialize(without_v1_fields=msg)
                    return {**msg, "params": _with_v1_initialize_params(params)}
                self.in_flight[key] = _InFlightInitialize()
            return msg

        if method is None and key is not None and key in self.pending_permissions:
            return self._handle_outgoing_permission_response(msg, key)
        if method in ("session/cancel", "session/close"):
            self._cancel_pending_permissions(msg.get("params"))
        if key is None or not isinstance(method, str):
            return msg

        raw_params = msg.get("params")
        params: _JsonRecord = raw_params if isinstance(raw_params, dict) else {}
        return self._handle_outgoing_v1_request(msg, key, method, params)

    def _cancel_pending_permissions(self, params: object) -> None:
        """Cancel the session's permission requests, as a v2 agent must on ``session/cancel``.

        A v1 agent instead waits for the client to answer them with ``cancelled``; a v2
        client waits for the agent's ``$/cancel_request``. The client's cancellation
        (``-32800``) reaches the v1 agent as the ``cancelled`` outcome.
        """
        if not isinstance(params, dict) or not isinstance(sid := params.get("sessionId"), str):
            return
        for request_id, session_id in list(self.pending_permissions.values()):
            if session_id == sid:
                self.enqueue_message({
                    "jsonrpc": "2.0",
                    "method": "$/cancel_request",
                    "params": {"requestId": request_id},
                })

    def _handle_outgoing_permission_response(self, msg: _JsonRecord, key: _IdKey) -> _JsonRecord:
        del self.pending_permissions[key]
        error = msg.get("error")
        if isinstance(error, dict) and error.get("code") == _REQUEST_CANCELLED:
            return {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"outcome": {"outcome": "cancelled"}},
            }
        return msg

    def _handle_outgoing_v1_request(
        self,
        msg: _JsonRecord,
        key: _IdKey,
        method: str,
        params: _JsonRecord,
    ) -> _JsonRecord | None:
        result: _JsonRecord | None = msg
        match method:
            case "session/new":
                self.in_flight[key] = _InFlightSessionNew()
                result = {
                    **msg,
                    "params": _rewrite_session_setup_params_for_v1(
                        params,
                        native_system_prompt=self.native_system_prompt,
                        antigravity_system_prompt=self.antigravity_system_prompt,
                        require_mcp_servers=True,
                    ),
                }
            case "session/resume":
                result = self._handle_outgoing_resume(msg, key, params)
            case "session/fork":
                self.in_flight[key] = _InFlightSessionFork()
                result = {
                    **msg,
                    "params": _rewrite_session_setup_params_for_v1(
                        params,
                        native_system_prompt=self.native_system_prompt,
                        antigravity_system_prompt=self.antigravity_system_prompt,
                    ),
                }
            case "auth/login":
                result = {**msg, "method": "authenticate"}
            case "auth/logout" if self.supports_logout:
                result = {**msg, "method": "logout"}
            case "auth/logout":
                self.enqueue_message({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "error": {
                        "code": _METHOD_NOT_FOUND,
                        "message": "auth/logout is not supported by this ACP v1 agent",
                    },
                })
                result = None
            case "session/list" if not self.supports_list:
                self.enqueue_message({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "error": {
                        "code": _METHOD_NOT_FOUND,
                        "message": "session/list is not supported by this ACP v1 agent",
                    },
                })
                result = None
            case "session/set_config_option":
                result = self._handle_outgoing_set_config_option(msg, key, params)
            case "session/prompt":
                result = self._handle_outgoing_prompt(msg, key, params)
            case "session/close" if not self.supports_close:
                result = self._handle_outgoing_close(msg, params)
            case "session/close" | "session/delete":
                if isinstance(session_id := params.get("sessionId"), str):
                    deleted = method == "session/delete"
                    self.in_flight[key] = _InFlightSessionEnd(session_id, deleted=deleted)
        return result

    def _forget_prompt_keys(self, session: _SessionState, *, deleted: bool) -> None:
        """The session ended. One that can be resumed keeps its messages, so also its keys."""
        if deleted or not (self.supports_load or self.supports_resume):
            session.prompt_keys.clear()

    def _handle_outgoing_close(self, msg: _JsonRecord, params: _JsonRecord) -> _JsonRecord | None:
        """Close a session of an agent without ``session/close``; may return a cancellation."""
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        session = self._get_session(session_id)
        session.close_requests.append(msg["id"])
        if session.active_prompt_key is None:
            self._finish_close(session)
            return None
        if session.close_timer is not None:  # Already closing
            return None
        session.close_timer = asyncio.get_running_loop().call_later(
            CLOSE_TIMEOUT_SECONDS, self._abandon_prompt, session_id, session
        )
        return {
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": session_id},
        }

    def _abandon_prompt(self, session_id: str, session: _SessionState) -> None:
        """The agent does not react to the cancellation: close the session regardless."""
        if session.active_prompt_key is not None:
            self.in_flight[session.active_prompt_key] = _InFlightAbandoned()
            session.active_prompt_key = None
        self._enqueue_update(
            session_id,
            {"sessionUpdate": "state_update", "state": "idle", "stopReason": "cancelled"},
        )
        self._finish_close(session)

    def _finish_close(self, session: _SessionState) -> None:
        if session.close_timer is not None:
            session.close_timer.cancel()
            session.close_timer = None
        session.closed = True
        self._forget_prompt_keys(session, deleted=False)
        for request_id in session.close_requests:
            self.enqueue_message({"jsonrpc": "2.0", "id": request_id, "result": {}})
        session.close_requests.clear()

    def _handle_outgoing_resume(
        self,
        msg: _JsonRecord,
        key: _IdKey,
        params: _JsonRecord,
    ) -> _JsonRecord | None:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        has_replay_from = params.get("replayFrom") is not None

        use_load: bool
        suppress_updates = False
        if has_replay_from:
            if self.supports_load:
                use_load = True
            elif self.supports_resume:
                use_load = False
            else:
                self.enqueue_message({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "error": {
                        "code": _METHOD_NOT_FOUND,
                        "message": "session/resume is not supported by this ACP v1 agent",
                    },
                })
                return None
        elif self.supports_resume:
            use_load = False
        elif self.supports_load:
            use_load = True
            suppress_updates = True
        else:
            self.enqueue_message({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "error": {
                    "code": _METHOD_NOT_FOUND,
                    "message": "session/resume is not supported by this ACP v1 agent",
                },
            })
            return None

        self.in_flight[key] = _InFlightSessionResume(
            session_id=session_id,
            suppress_updates=suppress_updates,
            replay=has_replay_from,
        )
        if session_id:
            session = self._get_session(session_id)
            session.open_message_kind = None
            session.closed = False
            session.clear_setup_state()
        if suppress_updates and session_id:
            self._get_session(session_id).suppress_updates_count += 1

        v1_params = {k: v for k, v in params.items() if k != "replayFrom"}
        return {
            **msg,
            "method": "session/load" if use_load else "session/resume",
            "params": _rewrite_session_setup_params_for_v1(
                v1_params,
                native_system_prompt=self.native_system_prompt,
                antigravity_system_prompt=self.antigravity_system_prompt,
                require_mcp_servers=use_load,
            ),
        }

    def _handle_outgoing_set_config_option(
        self,
        msg: _JsonRecord,
        key: _IdKey,
        params: _JsonRecord,
    ) -> _JsonRecord:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        raw_cid = params.get("configId")
        config_id = raw_cid if isinstance(raw_cid, str) else ""
        value = params.get("value")

        if config_id == V1_MODEL_CONFIG_ID:
            self.in_flight[key] = _InFlightSetConfigOption(
                session_id=session_id,
                config_id=config_id,
                value=value,
                translated_from="model",
            )
            return {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "method": "session/set_model",
                "params": {"sessionId": session_id, "modelId": value},
            }

        if config_id == V1_MODE_CONFIG_ID:
            self.in_flight[key] = _InFlightSetConfigOption(
                session_id=session_id,
                config_id=config_id,
                value=value,
                translated_from="mode",
            )
            return {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "method": "session/set_mode",
                "params": {"sessionId": session_id, "modeId": value},
            }

        self.in_flight[key] = _InFlightSetConfigOption(
            session_id=session_id,
            config_id=config_id,
            value=value,
        )
        # Strip v2's `type: "id"` discriminator for v1 servers; keep `type: "boolean"`
        # with a bool value since ACP v1.35 requires it for boolean options.
        if params.get("type") == "boolean" and isinstance(value, bool):
            v1_params = dict(params)
        else:
            v1_params = {k: v for k, v in params.items() if k != "type"}
        return {**msg, "params": v1_params}

    def _handle_outgoing_prompt(
        self,
        msg: _JsonRecord,
        key: _IdKey,
        params: _JsonRecord,
    ) -> _JsonRecord | None:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        session = self._get_session(session_id)
        idempotency_key = params.get("idempotencyKey")
        if isinstance(idempotency_key, str) and (
            inserted := session.prompt_keys.get(idempotency_key)
        ):  # A retry: answered like the first attempt, and the agent never sees it
            self.enqueue_message({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"messageId": inserted},
            })
            return None
        if session.active_prompt_key is not None:
            self.enqueue_message({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "error": {
                    "code": _METHOD_NOT_FOUND,
                    "message": "Steering is not supported by ACP v1 agents",
                },
            })
            return None

        self.prompt_seq += 1
        turn_seq = self.prompt_seq
        session.open_message_kind = None
        session.closed = False
        session.active_prompt_key = key
        self.in_flight[key] = _InFlightPrompt(session_id=session_id, turn_seq=turn_seq)
        message_id = f"{self.message_id_prefix}-prompt-{turn_seq}"
        if isinstance(idempotency_key, str):
            session.prompt_keys[idempotency_key] = message_id
        # Enqueue ack + running before forwarding so a fast v1 response can never
        # emit `idle` ahead of `running`.
        self.enqueue_message({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"messageId": message_id},
        })
        self.enqueue_message({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {"sessionUpdate": "state_update", "state": "running"},
            },
        })
        v1_params = {k: v for k, v in params.items() if k != "idempotencyKey"}
        return {**msg, "params": v1_params}

    # --- Incoming (agent -> client) --------------------------------------------------

    def handle_incoming(self, msg: _JsonRecord, raw_frame: bytes) -> None:
        """Translate one incoming message from the agent and enqueue for the client."""
        if self.mode == "v2":
            self.enqueue_bytes(raw_frame)
            return

        has_id = "id" in msg
        has_method = isinstance(msg.get("method"), str)

        if has_id and not has_method:
            self._handle_incoming_response(msg, raw_frame)
            return
        if not has_id and has_method:
            self._handle_incoming_notification(msg, raw_frame)
            return
        if has_id and has_method:
            self._handle_incoming_request(msg, raw_frame)
            return
        self.enqueue_bytes(raw_frame)

    def _handle_incoming_response(self, msg: _JsonRecord, raw_frame: bytes) -> None:
        key = _id_key(msg.get("id"))
        req = self.in_flight.pop(key, None) if key is not None else None
        if req is None:
            self.enqueue_bytes(raw_frame)
            return

        if isinstance(req, _InFlightSessionResume) and req.suppress_updates and req.session_id:
            session = self._get_session(req.session_id)
            session.suppress_updates_count = max(0, session.suppress_updates_count - 1)
            if "error" in msg and msg["error"] is not None and session.suppress_updates_count == 0:
                session.clear_setup_state()

        match req:
            case _InFlightInitialize():
                self._handle_initialize_response(msg, raw_frame, key, req)
            case _InFlightPrompt():
                self._handle_prompt_response(msg, key, req)
                session = self._get_session(req.session_id)
                if session.close_requests:
                    self._finish_close(session)
            case _InFlightAbandoned():
                pass
            case _ if "error" in msg and msg["error"] is not None:
                self.enqueue_bytes(raw_frame)
            case _InFlightSessionNew() | _InFlightSessionResume() | _InFlightSessionFork():
                self._handle_session_setup_response(msg, req)
            case _InFlightSetConfigOption():
                self._handle_set_config_option_response(msg, req)
            case _InFlightSessionEnd(session_id=session_id, deleted=deleted):
                if (ended := self.sessions.get(session_id)) is not None:
                    self._forget_prompt_keys(ended, deleted=deleted)
                self.enqueue_bytes(raw_frame)

    def _handle_initialize_response(
        self,
        msg: _JsonRecord,
        raw_frame: bytes,
        key: _IdKey | None,
        req: _InFlightInitialize,
    ) -> None:
        if "error" in msg and msg["error"] is not None:
            error = msg["error"]
            code = error.get("code") if isinstance(error, dict) else None
            retry = req.without_v1_fields
            if retry is not None and key is not None and code in _REFUSED_PARAMS_CODES:
                # A strict v2 agent refusing the v1 fields: ask again as the client wrote it.
                self.in_flight[key] = _InFlightInitialize()
                self.to_agent.append((_encode_frame(retry), key, raw_frame))
                return
            self.enqueue_bytes(raw_frame)
            return
        if "result" in msg and is_v1_initialize_result(raw_result := msg["result"]):
            self.mode = "v1"
            agent_caps = raw_result.get("agentCapabilities")
            if agent_caps is None:
                agent_caps = raw_result.get("capabilities")
            self.antigravity_system_prompt = _has_antigravity_system_prompt_append(agent_caps)
            load_cap: Any = None
            session_caps: Any = None
            if isinstance(agent_caps, dict):
                load_cap = agent_caps.get("loadSession")
                if load_cap is None:
                    load_cap = agent_caps.get("load_session")
                session_caps = agent_caps.get("sessionCapabilities")
                if session_caps is None:
                    session_caps = agent_caps.get("session_capabilities")
            self.supports_load = _to_capability_marker(load_cap) is not None
            self.supports_resume = (
                isinstance(session_caps, dict)
                and _to_capability_marker(session_caps.get("resume")) is not None
            )
            self.supports_list = (
                isinstance(session_caps, dict)
                and _to_capability_marker(session_caps.get("list")) is not None
            )
            self.supports_close = (
                isinstance(session_caps, dict)
                and _to_capability_marker(session_caps.get("close")) is not None
            )
            auth_caps = agent_caps.get("auth") if isinstance(agent_caps, dict) else None
            self.supports_logout = (
                isinstance(auth_caps, dict)
                and _to_capability_marker(auth_caps.get("logout")) is not None
            )
            self.native_system_prompt = isinstance(session_caps, dict) and isinstance(
                session_caps.get("systemPrompt"), dict
            )
            result = _normalize_initialize_result(
                raw_result,
                antigravity_system_prompt=self.antigravity_system_prompt,
            )
            info = V1CompatInfo(
                protocol_version=raw_result["protocolVersion"],
                agent_capabilities=agent_caps if isinstance(agent_caps, dict) else {},
                supports_load=self.supports_load,
                supports_resume=self.supports_resume,
                supports_list=self.supports_list,
                supports_close=self.supports_close,
            )
            result["_meta"] = {**result.get("_meta", {}), V1_COMPAT_META_KEY: info.to_meta()}
            self.enqueue_message({"jsonrpc": "2.0", "id": msg["id"], "result": result})
            return

        self.mode = "v2"
        self.in_flight.clear()
        self.enqueue_bytes(raw_frame)

    def _handle_prompt_response(
        self,
        msg: _JsonRecord,
        key: _IdKey | None,
        req: _InFlightPrompt,
    ) -> None:
        session = self._get_session(req.session_id)
        if session.active_prompt_key == key:
            session.active_prompt_key = None
        session.open_message_kind = None
        token_usage_seen, session.token_usage_seen = session.token_usage_seen, False

        if isinstance(raw_err := msg.get("error"), dict):
            raw_code = raw_err.get("code")
            code = raw_code if _is_int(raw_code) else _INTERNAL_ERROR
            raw_message = raw_err.get("message")
            message = raw_message if isinstance(raw_message, str) else "Agent error"
            err_obj: _JsonRecord = {
                "code": code,
                "message": format_rpc_error_detail(message, raw_err.get("data")),
            }
            if "data" in raw_err and raw_err["data"] is not None:
                err_obj["data"] = raw_err["data"]
            self.enqueue_message({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": req.session_id,
                    "update": {
                        "sessionUpdate": "state_update",
                        "state": "idle",
                        "stopReason": "error",
                        "error": err_obj,
                    },
                },
            })
            return

        raw_result = msg.get("result")
        result: _JsonRecord = raw_result if isinstance(raw_result, dict) else {}
        raw_stop = result.get("stopReason")
        stop_reason = raw_stop if isinstance(raw_stop, str) else "end_turn"
        # An agent in transition sends `token_usage` and the removed `usage`: the client
        # must not get the turn's tokens twice.
        usage = None if token_usage_seen else _normalize_usage(result.get("usage"))
        update: _JsonRecord = {
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": stop_reason,
        }
        if usage is not None:
            update["usage"] = usage
        self.enqueue_message({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": req.session_id, "update": update},
        })

    def _handle_session_setup_response(
        self,
        msg: _JsonRecord,
        req: _InFlightSessionNew | _InFlightSessionResume | _InFlightSessionFork,
    ) -> None:
        raw_result = msg.get("result")
        result: _JsonRecord = raw_result if isinstance(raw_result, dict) else {}
        if isinstance(req, _InFlightSessionResume):
            session_id = req.session_id
        else:
            raw_sid = result.get("sessionId")
            session_id = raw_sid if isinstance(raw_sid, str) else ""
        config_options = _normalize_session_config_options(result)
        available_commands = _normalize_available_commands(result.get("availableCommands"))
        pending_info: _JsonRecord | None = None
        pending_usage: _JsonRecord | None = None
        if session_id:
            session = self._get_session(session_id)
            if not config_options and session.setup_config_options:
                config_options = list(session.setup_config_options)
            if available_commands is None and session.setup_available_commands is not None:
                available_commands = list(session.setup_available_commands)
            pending_info = session.suppressed_session_info
            pending_usage = session.suppressed_usage
            session.clear_setup_state()
            session.config_options = config_options
            session.closed = False  # The agent may give the ID of a closed session again
            if not isinstance(req, _InFlightSessionResume):
                session.prompt_keys.clear()  # Those of the closed one
        v2_result: _JsonRecord = {"configOptions": config_options}
        if not isinstance(req, _InFlightSessionResume):
            v2_result["sessionId"] = session_id
        if available_commands is not None:
            v2_result["availableCommands"] = available_commands
        if isinstance(meta := result.get("_meta"), dict):
            v2_result["_meta"] = meta
        if isinstance(req, _InFlightSessionResume) and session_id:
            if pending_info is not None:
                self._enqueue_update(session_id, pending_info)
            if pending_usage is not None:
                self._enqueue_update(session_id, pending_usage)
            # v2: a requested replay ends with `replay_complete` (without it the client
            # takes the replay as truncated), then the current state, then the response.
            # A v1 agent answers load/resume only once it is ready, so it is idle.
            if req.replay:
                self._enqueue_update(session_id, {"sessionUpdate": "replay_complete"})
            self._enqueue_update(session_id, {"sessionUpdate": "state_update", "state": "idle"})
        self.enqueue_message({"jsonrpc": "2.0", "id": msg["id"], "result": v2_result})

    def _enqueue_update(self, session_id: str, update: _JsonRecord) -> None:
        self.enqueue_message({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        })

    def _handle_set_config_option_response(
        self,
        msg: _JsonRecord,
        req: _InFlightSetConfigOption,
    ) -> None:
        session = self._get_session(req.session_id)
        if req.translated_from in ("model", "mode"):
            session.config_options = [
                {**opt, "currentValue": req.value} if opt.get("configId") == req.config_id else opt
                for opt in session.config_options
            ]
            self.enqueue_message({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {"configOptions": session.config_options},
            })
            return

        raw_result = msg.get("result")
        result: _JsonRecord = raw_result if isinstance(raw_result, dict) else {}
        normalized = _normalize_config_options(result.get("configOptions"))
        session.config_options = _preserve_synthetic_options(normalized, session.config_options)
        v2_result: _JsonRecord = {"configOptions": session.config_options}
        if isinstance(meta := result.get("_meta"), dict):
            v2_result["_meta"] = meta
        self.enqueue_message({"jsonrpc": "2.0", "id": msg["id"], "result": v2_result})

    def _handle_incoming_notification(self, msg: _JsonRecord, raw_frame: bytes) -> None:
        if (
            msg.get("method") == "session/update"
            and isinstance(params := msg.get("params"), dict)
            and isinstance(session_id := params.get("sessionId"), str)
            and isinstance(update := params.get("update"), dict)
            and self._translate_session_update(params, session_id, update)
        ):
            return
        self.enqueue_bytes(raw_frame)

    def _has_in_flight_session_setup(self) -> bool:
        return any(
            isinstance(req, _InFlightSessionNew | _InFlightSessionResume | _InFlightSessionFork)
            for req in self.in_flight.values()
        )

    def _translate_session_update(
        self,
        params: _JsonRecord,
        session_id: str,
        update: _JsonRecord,
    ) -> bool:
        session = self._get_session(session_id)
        if session.closed:
            return True
        kind = update.get("sessionUpdate")
        if session.suppress_updates_count > 0:
            # During a load without replay, drop history updates but keep current state.
            if kind == "session_info_update":
                existing = session.suppressed_session_info
                session.suppressed_session_info = (
                    {**existing, **update} if existing is not None else dict(update)
                )
            elif kind == "usage_update":
                session.suppressed_usage = dict(update)
            elif kind == "available_commands_update":
                session.setup_available_commands = (
                    _normalize_available_commands(update.get("availableCommands")) or []
                )
            elif kind == "config_option_update":
                normalized = _normalize_config_options(update.get("configOptions"))
                session.config_options = _preserve_synthetic_options(
                    normalized, session.config_options
                )
                session.setup_config_options = list(session.config_options)
            elif (
                kind == "current_mode_update"
                and isinstance(mode_id := update.get("currentModeId"), str)
                and any(opt.get("category") == "mode" for opt in session.config_options)
            ):
                session.config_options = [
                    {**opt, "currentValue": mode_id} if opt.get("category") == "mode" else opt
                    for opt in session.config_options
                ]
                session.setup_config_options = list(session.config_options)
            return True
        v2_update: _JsonRecord | None = None
        if kind == "token_usage":  # passed on as it is
            session.token_usage_seen = True

        if kind in ("agent_message_chunk", "agent_thought_chunk", "user_message_chunk"):
            raw_mid = update.get("messageId")
            if isinstance(raw_mid, str):
                message_id = raw_mid
                session.open_message_kind = None
            else:
                # Without IDs, chunks of one kind that follow each other are one message
                if session.open_message_kind != kind:
                    session.open_message_kind = kind
                    session.message_seq += 1
                message_id = f"{self.message_id_prefix}-{kind}-{session.message_seq}"
            v2_update = {**update, "messageId": message_id}
        elif kind in ("tool_call", "tool_call_update"):
            if kind == "tool_call":  # An update may belong to an earlier call
                session.open_message_kind = None
            v2_update = {**update, "sessionUpdate": "tool_call_update"}
            if "content" in update and update["content"] is not None:
                v2_update["content"] = _normalize_tool_call_content(update["content"])
        elif kind == "plan":
            session.open_message_kind = None
            raw_entries = update.get("entries")
            v2_update = {
                "sessionUpdate": "plan_update",
                "plan": {
                    "type": "items",
                    "planId": "default",
                    "entries": raw_entries if isinstance(raw_entries, list) else [],
                },
            }
            if isinstance(meta := update.get("_meta"), dict):
                v2_update["_meta"] = meta
        elif kind == "available_commands_update":
            cmds = _normalize_available_commands(update.get("availableCommands")) or []
            if self._has_in_flight_session_setup():
                session.setup_available_commands = cmds
            v2_update = {**update, "availableCommands": cmds}
        elif kind == "config_option_update":
            normalized = _normalize_config_options(update.get("configOptions"))
            session.config_options = _preserve_synthetic_options(normalized, session.config_options)
            if self._has_in_flight_session_setup():
                session.setup_config_options = list(session.config_options)
            v2_update = {**update, "configOptions": session.config_options}
        elif kind == "current_mode_update" and isinstance(
            mode_id := update.get("currentModeId"), str
        ):
            if not any(opt.get("category") == "mode" for opt in session.config_options):
                return True
            session.config_options = [
                {**opt, "currentValue": mode_id} if opt.get("category") == "mode" else opt
                for opt in session.config_options
            ]
            if self._has_in_flight_session_setup():
                session.setup_config_options = list(session.config_options)
            v2_update = {
                "sessionUpdate": "config_option_update",
                "configOptions": session.config_options,
            }

        if v2_update is None:
            return False
        self.enqueue_message({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {**params, "update": v2_update},
        })
        return True

    def _handle_incoming_request(self, msg: _JsonRecord, raw_frame: bytes) -> None:
        if msg.get("method") == "session/request_permission" and isinstance(
            params := msg.get("params"), dict
        ):
            raw_tc = params.get("toolCall")
            tool_call = raw_tc if isinstance(raw_tc, dict) else None
            raw_title = params.get("title")
            tc_title = tool_call.get("title") if tool_call is not None else None
            title = (
                raw_title
                if isinstance(raw_title, str) and raw_title
                else tc_title
                if isinstance(tc_title, str) and tc_title
                else "Permission required"
            )
            subject = params.get("subject")
            if (
                subject is None
                and tool_call is not None
                and isinstance(tool_call.get("toolCallId"), str)
            ):
                tc_copy: _JsonRecord = dict(tool_call)
                if "content" in tc_copy and tc_copy["content"] is not None:
                    tc_copy["content"] = _normalize_tool_call_content(tc_copy["content"])
                subject = {"type": "tool_call", "toolCall": tc_copy}

            v2_params: _JsonRecord = {
                "sessionId": params.get("sessionId"),
                "title": title,
                "options": params.get("options"),
            }
            if isinstance(desc := params.get("description"), str):
                v2_params["description"] = desc
            if subject is not None:
                v2_params["subject"] = subject
            if isinstance(meta := params.get("_meta"), dict):
                v2_params["_meta"] = meta
            if (key := _id_key(msg["id"])) is not None and isinstance(
                session_id := params.get("sessionId"), str
            ):
                self.pending_permissions[key] = (msg["id"], session_id)
            self.enqueue_message({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "method": msg["method"],
                "params": v2_params,
            })
            return

        self.enqueue_bytes(raw_frame)


_REFUSED_PARAMS_CODES = (-32602, -32600)
"""Invalid params / invalid request: how a strict agent refuses fields it does not know."""


class _V1CompatWriter(ByteSendStream):
    """Wraps a ``ByteSendStream`` to translate outgoing v2 frames for a v1 agent."""

    def __init__(
        self, inner: ByteSendStream, bridge: _V1CompatBridge, lock: asyncio.Lock | None = None
    ) -> None:
        self._inner = inner
        self._bridge = bridge
        self._pending: list[bytes] = []
        self._lock = lock or asyncio.Lock()
        """Held for each write to the agent: the reader writes there too (it repeats a
        refused ``initialize``), and a byte stream takes one ``send()`` at a time."""

    async def _write(self, data: bytes) -> None:
        async with self._lock:
            await self._inner.send(data)

    async def send(self, item: bytes) -> None:
        if self._bridge.mode == "v2" and not self._pending:
            await self._write(item)
            return
        if b"\n" not in item:
            self._pending.append(item)
            return
        first, *rest = item.split(b"\n")
        self._pending.append(first)
        frames = [b"".join(self._pending), *rest[:-1]]
        self._pending = [rest[-1]] if rest[-1] else []
        for frame in frames:
            await self._send_frame(frame)

    async def _send_frame(self, frame: bytes) -> None:
        raw_line = frame + b"\n"
        if self._bridge.mode == "v2":
            await self._write(raw_line)
            return
        msg = _try_decode_dict(frame)
        if msg is None:
            await self._write(raw_line)
            return
        forwarded = self._bridge.handle_outgoing(msg)
        if forwarded is None:
            return
        await self._write(raw_line if forwarded is msg else _encode_frame(forwarded))

    async def aclose(self) -> None:
        await self._inner.aclose()


class _V1CompatReader(ByteReceiveStream):
    """Wraps a ``ByteReceiveStream`` to translate incoming v1 frames for a v2 client."""

    def __init__(
        self,
        inner: ByteReceiveStream,
        bridge: _V1CompatBridge,
        agent: ByteSendStream | None = None,
        agent_lock: asyncio.Lock | None = None,
    ) -> None:
        self._inner = inner
        self._bridge = bridge
        self._agent = agent
        self._agent_lock = agent_lock or asyncio.Lock()
        """The writer's lock (see :class:`_V1CompatWriter`)."""
        self._in_pending: list[bytes] = []
        self._read_task: asyncio.Task[bytes] | None = None
        self._eof = False
        self._closed = False

    def _pop_to_client(self, max_bytes: int) -> bytes:
        data = self._bridge.to_client.popleft()
        if len(data) > max_bytes:
            self._bridge.to_client.appendleft(data[max_bytes:])
            data = data[:max_bytes]
        if not self._bridge.to_client and self._bridge._to_client_event is not None:
            self._bridge._to_client_event.clear()
        return data

    async def _flush_to_agent(self) -> None:
        """Send the bridge's own requests to the agent (the repeated ``initialize``)."""
        while self._bridge.to_agent:
            frame, key, fallback = self._bridge.to_agent.popleft()
            try:
                if self._agent is None:
                    raise anyio.ClosedResourceError  # noqa: TRY301
                async with self._agent_lock:
                    await self._agent.send(frame)
            except Exception:  # noqa: BLE001
                # Cannot ask again: the client gets the agent's answer to the first try.
                self._bridge.in_flight.pop(key, None)
                self._bridge.enqueue_bytes(fallback)

    def _give_up_asking_again(self) -> None:
        """The agent is gone: the client gets its answers to the first tries."""
        while self._bridge.to_agent:
            _frame, key, fallback = self._bridge.to_agent.popleft()
            self._bridge.in_flight.pop(key, None)
            self._bridge.enqueue_bytes(fallback)

    def _process_incoming_frame(self, frame: bytes, *, newline: bool) -> None:
        raw_frame = frame + (b"\n" if newline else b"")
        msg = _try_decode_dict(frame)
        if msg is None:
            if raw_frame:
                self._bridge.enqueue_bytes(raw_frame)
            return
        self._bridge.handle_incoming(msg, raw_frame)

    def _feed_chunk(self, chunk: bytes) -> None:
        if self._bridge.mode == "v2":
            if self._in_pending:
                self._in_pending.append(chunk)
                self._bridge.enqueue_bytes(b"".join(self._in_pending))
                self._in_pending.clear()
            else:
                self._bridge.enqueue_bytes(chunk)
            return
        if b"\n" not in chunk:
            self._in_pending.append(chunk)
            return
        first, *rest = chunk.split(b"\n")
        self._in_pending.append(first)
        self._process_incoming_frame(b"".join(self._in_pending), newline=True)
        self._in_pending.clear()
        *complete, last = rest
        for idx, frame in enumerate(complete):
            if self._bridge.mode == "v2":
                tail = b"\n".join([*complete[idx:], last])
                if tail:
                    self._bridge.enqueue_bytes(tail)
                return
            self._process_incoming_frame(frame, newline=True)
        if last:
            if self._bridge.mode == "v2":
                self._bridge.enqueue_bytes(last)
            else:
                self._in_pending.append(last)

    async def receive(self, max_bytes: int = 65536) -> bytes:
        if self._closed:
            raise anyio.ClosedResourceError

        while True:
            if self._bridge.to_client:
                return self._pop_to_client(max_bytes)

            if (
                self._bridge.mode == "v2"
                and self._read_task is None
                and not self._in_pending
                and not self._eof
            ):
                return await self._inner.receive(max_bytes)

            if self._eof:
                if self._in_pending:
                    trailing = b"".join(self._in_pending)
                    self._in_pending.clear()
                    self._process_incoming_frame(trailing, newline=False)
                    # A refusal as the agent's last words: nobody is left to ask again.
                    self._give_up_asking_again()
                    if self._bridge.to_client:
                        return self._pop_to_client(max_bytes)
                raise anyio.EndOfStream

            if self._read_task is None:
                self._read_task = asyncio.create_task(self._inner.receive(max_bytes))

            if not self._read_task.done():
                event = self._bridge.ensure_event()
                event.clear()
                if self._bridge.to_client:
                    return self._pop_to_client(max_bytes)
                wait_task = asyncio.create_task(event.wait())
                try:
                    await asyncio.wait(
                        {self._read_task, wait_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except BaseException:
                    with anyio.CancelScope(shield=True):
                        wait_task.cancel()
                        if self._read_task is not None and not self._read_task.done():
                            self._read_task.cancel()
                            with contextlib.suppress(BaseException):
                                await self._read_task
                            self._read_task = None
                        with contextlib.suppress(BaseException):
                            await wait_task
                    raise
                finally:
                    if not wait_task.done():
                        wait_task.cancel()
                    with (
                        anyio.CancelScope(shield=True),
                        contextlib.suppress(asyncio.CancelledError),
                    ):
                        await wait_task

            if self._bridge.to_client:
                return self._pop_to_client(max_bytes)

            if self._read_task is not None and self._read_task.done():
                task = self._read_task
                self._read_task = None
                try:
                    chunk = task.result()
                except anyio.EndOfStream:
                    self._eof = True
                    continue
                self._feed_chunk(chunk)
                await self._flush_to_agent()

    async def aclose(self) -> None:
        self._closed = True
        if self._read_task is not None:
            if not self._read_task.done():
                self._read_task.cancel()
                with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
                    await self._read_task
            elif not self._read_task.cancelled():
                self._read_task.exception()
            self._read_task = None
        await self._inner.aclose()


def wrap_v1_compat(
    writer: ByteSendStream,
    reader: ByteReceiveStream,
) -> tuple[ByteSendStream, ByteReceiveStream]:
    """Wrap agent byte streams so a v2 client can transparently drive v1 agents.

    The returned ``(writer, reader)`` pair plugs directly into
    :class:`~aclientp.v2.client.ClientSideConnection`::

        conn = ClientSideConnection(client, *wrap_v1_compat(writer, reader))

    Works over every transport ``aclientp`` exposes as newline-delimited JSON
    byte streams (stdio, WebSocket, Streamable HTTP, and in-memory streams).
    Once the agent answers ``initialize`` with a real ACP v2 response
    (``protocolVersion == 2`` with ``info``), both streams switch to direct
    pass-through. For a v1 agent, :func:`v1_compat_info` on the ``initialize``
    response tells which session methods it really supports.

    Args:
        writer: Stream carrying outgoing JSON-RPC frames to the agent.
        reader: Stream carrying incoming JSON-RPC frames from the agent.

    Returns:
        Wrapped ``(writer, reader)`` byte streams.
    """
    bridge = _V1CompatBridge()
    lock = asyncio.Lock()  # the reader repeats a refused `initialize` on the writer's stream
    return _V1CompatWriter(writer, bridge, lock), _V1CompatReader(reader, bridge, writer, lock)


__all__ = [
    "V1_COMPAT_META_KEY",
    "V1_MODEL_CONFIG_ID",
    "V1_MODE_CONFIG_ID",
    "V1CompatInfo",
    "format_rpc_error_detail",
    "is_v1_initialize_result",
    "v1_compat_info",
    "wrap_v1_compat",
]
