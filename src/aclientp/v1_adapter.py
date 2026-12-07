"""Bidirectional ACP v1 <-> v2 JSON-RPC message adapter for the agent side.

An agent written against ACP v2 (:class:`~aclientp.v2.agent.AgentSideConnection`)
speaks ``protocolVersion == 2``, while many existing clients (such as Zed) connect
with ACP v1 (``protocolVersion == 1``). :func:`wrap_v1_client` wraps the
``(writer, reader)`` byte streams passed to ``AgentSideConnection`` and inspects
the client's ``initialize`` request:

- Real ACP v2 (or newer) clients (``protocolVersion >= 2``) switch both streams to
  zero-overhead pass-through once ``initialize`` succeeds.
- ACP v1 clients (``protocolVersion < 2``, including legacy date strings such as
  ``"2024-11-05"`` coerced to ``0``) are translated in place on raw JSON dicts so
  the v2 agent serves a spec-compliant v1 client without a separate v1
  implementation.

Concurrent ``session/prompt`` handling:
    Every v1 ``session/prompt`` is forwarded immediately to the v2 agent (which
    may steer or queue) and held per session. ``idle`` means no foreground work
    is left, so each ``state_update`` with ``state: "idle"`` answers every held
    v1 prompt the agent had accepted (answered the v2 prompt) by then, with its
    ``stopReason``/``usage`` (or a JSON-RPC error when ``stopReason == "error"``
    or ``error`` is present): prompts steered into a running turn and prompts
    queued behind it alike. A prompt not accepted yet waits for the next ``idle``.

Dropped v2 ``session/update`` variants (no baseline v1 equivalent):
    - ``state_update`` (``running``, ``requires_action``, ``unknown``, custom
      states, and ``idle`` when no v1 prompt is held for the session)
    - ``replay_complete``
    - ``plan_update`` with non-``"items"`` plans (e.g. ``markdown``) and
      ``plan_removed``
    - ``subagent_update`` (folded into the parent tool call's title; update
      itself dropped) and all child-session updates other than streamed
      ``agent_message_chunk`` / ``agent_message`` text
    - ``session_message`` and ``session_message_chunk``
    - ``cursor_update``
    - ``notice``
    - ``compaction_update`` and ``compaction_summary_chunk``
    - ``prompt_suggestions_update`` (dropped unless the v1 client advertised
      ``clientCapabilities.session.promptSuggestions``)
    - Unknown / future ``sessionUpdate`` types

Dropped v1 client notifications (not in v2):
    Any client-to-agent notification other than ``session/cancel``,
    ``mcp/message``, ``$/cancel_request``, and ``_``-prefixed extension
    notifications.
"""

import asyncio
import base64
from collections import deque
import contextlib
from dataclasses import dataclass, field
from typing import Any

import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream

from aclientp._v1_common import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    V1_PROTOCOL_VERSION,
    V2_PROTOCOL_VERSION,
    CompatMode,
    IdKey,
    JsonRecord,
    encode_frame,
    id_key,
    is_int,
    normalize_implementation,
    normalize_usage,
    to_capability_marker,
    try_decode_dict,
)
from aclientp.schema.lenient import coerce_protocol_version, is_protocol_version


_V1_STOP_REASONS = frozenset({
    "end_turn",
    "max_tokens",
    "max_turn_requests",
    "refusal",
    "cancelled",
})

_V1_TOOL_KINDS = frozenset({
    "read",
    "edit",
    "delete",
    "move",
    "search",
    "execute",
    "think",
    "fetch",
    "switch_mode",
    "other",
})

_V1_TOOL_STATUSES = frozenset({"pending", "in_progress", "completed", "failed"})

_V1_PERMISSION_KINDS = frozenset({"allow_once", "allow_always", "reject_once", "reject_always"})

_V1_PLAN_STATUSES = frozenset({"pending", "in_progress", "completed"})
_V1_PLAN_PRIORITIES = frozenset({"high", "medium", "low"})

_V2_CLIENT_NOTIFICATIONS = frozenset({"session/cancel", "mcp/message", "$/cancel_request"})

_V1_SESSION_OPTIONAL_CAP_KEYS = (
    "fork",
    "delete",
    "archive",
    "status",
    "options",
    "title",
    "additionalDirectories",
    "systemPrompt",
)


# --- In-flight request tracking ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _InFlightInitialize:
    is_v1: bool


@dataclass(frozen=True, slots=True)
class _InFlightSessionSetup:
    method: str  # "session/new", "session/load", "session/resume", "session/fork"
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class _InFlightSessionOptions:
    pass


@dataclass(frozen=True, slots=True)
class _InFlightSessionStatus:
    pass


@dataclass(frozen=True, slots=True)
class _InFlightSessionList:
    pass


@dataclass(frozen=True, slots=True)
class _InFlightSessionClose:
    session_id: str


@dataclass(frozen=True, slots=True)
class _InFlightSetConfigOption:
    session_id: str


@dataclass(frozen=True, slots=True)
class _InFlightSetMode:
    session_id: str


@dataclass(slots=True)
class _HeldPrompt:
    client_id: Any
    session_id: str
    answered: bool = False
    accepted: bool = False
    """The v2 agent answered the prompt: its message is part of the session's work."""


@dataclass(frozen=True, slots=True)
class _InFlightPrompt:
    session_id: str
    held: _HeldPrompt


type _InFlightRequest = (
    _InFlightInitialize
    | _InFlightSessionSetup
    | _InFlightSessionOptions
    | _InFlightSessionStatus
    | _InFlightSessionList
    | _InFlightSessionClose
    | _InFlightSetConfigOption
    | _InFlightSetMode
    | _InFlightPrompt
)


# --- Per-session & entity state ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _StaticContentItem:
    item: JsonRecord


@dataclass(frozen=True, slots=True)
class _TerminalRefItem:
    terminal_id: str


@dataclass(frozen=True, slots=True)
class _SubagentRefItem:
    child_session_id: str


type _StoredContentItem = _StaticContentItem | _TerminalRefItem | _SubagentRefItem


@dataclass(slots=True)
class _ToolCallState:
    tool_call_id: str
    started: bool = False
    title: str | None = None
    items: list[_StoredContentItem] = field(default_factory=list)


@dataclass(slots=True)
class _TerminalState:
    terminal_id: str
    command: str | None = None
    cwd: str | None = None
    output_bytes: bytearray = field(default_factory=bytearray)
    exit_status: JsonRecord | None = None


@dataclass(slots=True)
class _ChildSessionState:
    child_session_id: str
    parent_session_id: str
    parent_tool_call_id: str | None = None
    title: str | None = None
    text_parts: list[str] = field(default_factory=list)
    streamed_message_ids: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _SessionState:
    mode_config_id: str | None = None
    last_mode_id: str | None = None
    pending_prompts: deque[_HeldPrompt] = field(default_factory=deque)
    tool_calls: dict[str, _ToolCallState] = field(default_factory=dict)
    terminals: dict[str, _TerminalState] = field(default_factory=dict)
    terminal_tool_calls: dict[str, set[str]] = field(default_factory=dict)
    streamed_message_ids: set[str] = field(default_factory=set)


# --- Pure translation helpers --------------------------------------------------------


def _marker_enabled(mapping: object, key: str) -> bool:
    if not isinstance(mapping, dict):
        return False
    val = mapping.get(key)
    return val is True or isinstance(val, dict)


def _translate_initialize_request_to_v2(params: JsonRecord) -> tuple[JsonRecord, bool]:
    """Translate a v1 ``initialize`` request payload to v2 shape.

    Returns:
        Tuple of ``(v2_params, client_supports_prompt_suggestions)``.
    """
    client_supports_prompt_suggestions = False
    v2_caps: JsonRecord = {}
    raw_caps = params.get("clientCapabilities")
    if isinstance(raw_caps, dict):
        raw_auth = raw_caps.get("auth")
        if isinstance(raw_auth, dict):
            auth_out: JsonRecord = {}
            if (marker := to_capability_marker(raw_auth.get("terminal"))) is not None:
                auth_out["terminal"] = marker
            if isinstance(auth_meta := raw_auth.get("_meta"), dict):
                auth_out["_meta"] = auth_meta
            if auth_out:
                v2_caps["auth"] = auth_out

        raw_elic = raw_caps.get("elicitation")
        if isinstance(raw_elic, dict):
            elic_out: JsonRecord = {}
            for key in ("form", "url"):
                if (marker := to_capability_marker(raw_elic.get(key))) is not None:
                    elic_out[key] = marker
            if isinstance(elic_meta := raw_elic.get("_meta"), dict):
                elic_out["_meta"] = elic_meta
            if elic_out:
                v2_caps["elicitation"] = elic_out

        raw_sess = raw_caps.get("session")
        if isinstance(raw_sess, dict):
            raw_ps = raw_sess.get("promptSuggestions")
            if isinstance(raw_ps, dict):
                client_supports_prompt_suggestions = True
                ps_out: JsonRecord = {}
                for key in ("image", "audio", "embeddedContext"):
                    if (marker := to_capability_marker(raw_ps.get(key))) is not None:
                        ps_out[key] = marker
                if isinstance(ps_meta := raw_ps.get("_meta"), dict):
                    ps_out["_meta"] = ps_meta
                v2_caps["session"] = {"promptSuggestions": ps_out}

        if isinstance(caps_meta := raw_caps.get("_meta"), dict):
            v2_caps["_meta"] = caps_meta

    out: JsonRecord = {
        "protocolVersion": V2_PROTOCOL_VERSION,
        "info": normalize_implementation(params.get("clientInfo"), default_name="client"),
    }
    if v2_caps:
        out["capabilities"] = v2_caps
    if isinstance(meta := params.get("_meta"), dict):
        out["_meta"] = meta
    return out, client_supports_prompt_suggestions


def _translate_auth_methods_to_v1(raw_auth: object) -> list[JsonRecord]:
    if not isinstance(raw_auth, list):
        return []
    methods: list[JsonRecord] = []
    for entry in raw_auth:
        if not isinstance(entry, dict):
            continue
        raw_mid = entry.get("methodId")
        raw_id = entry.get("id")
        method_id = (
            raw_mid if isinstance(raw_mid, str) else raw_id if isinstance(raw_id, str) else None
        )
        if method_id is None:
            continue
        raw_name = entry.get("name")
        name = raw_name if isinstance(raw_name, str) and raw_name else method_id
        method_type = entry.get("type")
        if method_type not in (None, "agent", "terminal"):
            continue
        out: JsonRecord = {"id": method_id, "name": name}
        if isinstance(desc := entry.get("description"), str):
            out["description"] = desc
        if isinstance(meta := entry.get("_meta"), dict):
            out["_meta"] = meta
        if method_type == "terminal":
            out["type"] = "terminal"
            if isinstance(raw_args := entry.get("args"), list):
                out["args"] = [a for a in raw_args if isinstance(a, str)]
            raw_env = entry.get("env")
            if isinstance(raw_env, list):
                env_map: dict[str, str] = {}
                for item in raw_env:
                    if (
                        isinstance(item, dict)
                        and isinstance(k := item.get("name"), str)
                        and isinstance(v := item.get("value"), str)
                    ):
                        env_map[k] = v
                if env_map:
                    out["env"] = env_map
            elif isinstance(raw_env, dict):
                out["env"] = {
                    k: v for k, v in raw_env.items() if isinstance(k, str) and isinstance(v, str)
                }
        methods.append(out)
    return methods


def _translate_initialize_response_to_v1(result: JsonRecord) -> JsonRecord:
    """Translate a v2 ``initialize`` response payload to v1 shape."""
    raw_caps = result.get("capabilities")
    caps: JsonRecord = raw_caps if isinstance(raw_caps, dict) else {}
    raw_session = caps.get("session")
    has_session = isinstance(raw_session, dict)
    session_v2: JsonRecord = raw_session if has_session else {}

    raw_prompt = session_v2.get("prompt")
    prompt_caps: JsonRecord = {
        "image": _marker_enabled(raw_prompt, "image"),
        "audio": _marker_enabled(raw_prompt, "audio"),
        "embeddedContext": _marker_enabled(raw_prompt, "embeddedContext"),
    }
    if isinstance(raw_prompt, dict) and isinstance(p_meta := raw_prompt.get("_meta"), dict):
        prompt_caps["_meta"] = p_meta

    raw_mcp = session_v2.get("mcp")
    mcp_caps: JsonRecord = {
        "http": _marker_enabled(raw_mcp, "http"),
        "sse": False,
        "acp": _marker_enabled(raw_mcp, "acp"),
    }
    if isinstance(raw_mcp, dict) and isinstance(m_meta := raw_mcp.get("_meta"), dict):
        mcp_caps["_meta"] = m_meta

    session_caps_v1: JsonRecord = {}
    if has_session:
        # v2 baseline session capability guarantees list, resume (with replay), and close.
        session_caps_v1["list"] = {}
        session_caps_v1["resume"] = {}
        session_caps_v1["close"] = {}
        for key in _V1_SESSION_OPTIONAL_CAP_KEYS:
            if isinstance(val := session_v2.get(key), dict):
                session_caps_v1[key] = val
        if isinstance(s_meta := session_v2.get("_meta"), dict):
            session_caps_v1["_meta"] = s_meta

    auth_methods = _translate_auth_methods_to_v1(result.get("authMethods"))

    auth_caps_v1: JsonRecord = {}
    if isinstance(raw_auth_caps := caps.get("auth"), dict):
        if isinstance(status_cap := raw_auth_caps.get("status"), dict):
            auth_caps_v1["status"] = status_cap
        if isinstance(a_meta := raw_auth_caps.get("_meta"), dict):
            auth_caps_v1["_meta"] = a_meta
    if auth_methods:
        # v2 agents advertising non-empty authMethods MUST support auth/logout.
        auth_caps_v1["logout"] = {}

    agent_caps: JsonRecord = {
        "loadSession": has_session,
        "promptCapabilities": prompt_caps,
        "mcpCapabilities": mcp_caps,
        "sessionCapabilities": session_caps_v1,
    }
    if auth_caps_v1:
        agent_caps["auth"] = auth_caps_v1
    if isinstance(providers_cap := caps.get("providers"), dict):
        agent_caps["providers"] = providers_cap
    if isinstance(c_meta := caps.get("_meta"), dict):
        agent_caps["_meta"] = c_meta

    out: JsonRecord = {
        "protocolVersion": V1_PROTOCOL_VERSION,
        "agentInfo": normalize_implementation(result.get("info"), default_name="agent"),
        "agentCapabilities": agent_caps,
        "authMethods": auth_methods,
    }
    if isinstance(meta := result.get("_meta"), dict):
        out["_meta"] = meta
    return out


def _translate_mcp_servers_to_v2(raw_servers: object) -> list[Any]:
    if not isinstance(raw_servers, list):
        return []
    out: list[Any] = []
    for entry in raw_servers:
        if isinstance(entry, dict) and "type" not in entry:
            out.append({"type": "stdio", **entry})
        else:
            out.append(entry)
    return out


def _translate_initial_config_options_to_v2(raw_options: object) -> list[Any]:
    if not isinstance(raw_options, list):
        return []
    out: list[Any] = []
    for entry in raw_options:
        if isinstance(entry, dict):
            if entry.get("type") == "boolean":
                out.append(entry)
            else:
                out.append({**entry, "type": "id"})
        else:
            out.append(entry)
    return out


def _translate_session_setup_params_to_v2(
    params: JsonRecord,
    *,
    add_replay_from_start: bool = False,
) -> JsonRecord:
    out: JsonRecord = dict(params)
    if "mcpServers" in out and isinstance(out["mcpServers"], list):
        out["mcpServers"] = _translate_mcp_servers_to_v2(out["mcpServers"])
    if "configOptions" in out and isinstance(out["configOptions"], list):
        out["configOptions"] = _translate_initial_config_options_to_v2(out["configOptions"])
    if add_replay_from_start:
        out["replayFrom"] = {"type": "start"}
    return out


def _translate_set_config_option_params_to_v2(params: JsonRecord) -> JsonRecord:
    if params.get("type") == "boolean":
        return dict(params)
    return {**params, "type": "id"}


def _translate_select_options_to_v1(
    options: object,
) -> tuple[list[JsonRecord] | None, list[JsonRecord]]:
    """Translate v2 select options to v1 shape and return flattened choice list."""
    if not isinstance(options, list) or not options:
        return None, []
    translated: list[JsonRecord] = []
    flat_choices: list[JsonRecord] = []
    for entry in options:
        if not isinstance(entry, dict):
            continue
        if isinstance(raw_sub := entry.get("options"), list):
            group_id = "group"
            for key in ("groupId", "group", "id", "name"):
                if isinstance(candidate := entry.get(key), str):
                    group_id = candidate
                    break
            sub_options: list[JsonRecord] = []
            for opt in raw_sub:
                if not isinstance(opt, dict):
                    continue
                val = opt.get("value")
                name = opt.get("name")
                if isinstance(val, str) and isinstance(name, str):
                    sub_item: JsonRecord = {"value": val, "name": name}
                    if isinstance(desc := opt.get("description"), str):
                        sub_item["description"] = desc
                    if isinstance(o_meta := opt.get("_meta"), dict):
                        sub_item["_meta"] = o_meta
                    sub_options.append(sub_item)
                    flat_choices.append(sub_item)
            raw_gname = entry.get("name")
            group_item: JsonRecord = {
                "group": group_id,
                "name": raw_gname if isinstance(raw_gname, str) else group_id,
                "options": sub_options,
            }
            if isinstance(g_meta := entry.get("_meta"), dict):
                group_item["_meta"] = g_meta
            translated.append(group_item)
        elif isinstance(val := entry.get("value"), str):
            raw_oname = entry.get("name")
            item: JsonRecord = {
                "value": val,
                "name": raw_oname if isinstance(raw_oname, str) else val,
            }
            if isinstance(desc := entry.get("description"), str):
                item["description"] = desc
            if isinstance(o_meta := entry.get("_meta"), dict):
                item["_meta"] = o_meta
            translated.append(item)
            flat_choices.append(item)
    return (translated or None), flat_choices


def _translate_config_options_to_v1(
    raw: object,
) -> tuple[list[JsonRecord], JsonRecord | None, str | None, str | None]:
    """Translate v2 ``configOptions`` to v1 shape and synthesize v1 ``modes``.

    Returns:
        ``(v1_options, modes_state, mode_config_id, current_mode_id)``.
    """
    if not isinstance(raw, list):
        return [], None, None, None
    v1_options: list[JsonRecord] = []
    modes_state: JsonRecord | None = None
    mode_config_id: str | None = None
    current_mode_id: str | None = None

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
        base: JsonRecord = {
            "id": config_id,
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
            v1_options.append({**base, "type": "boolean", "currentValue": current_value})
        elif entry_type in ("select", None) and isinstance(current_value, str):
            translated_opts, flat_choices = _translate_select_options_to_v1(entry.get("options"))
            if translated_opts is None:
                continue
            v1_options.append({
                **base,
                "type": "select",
                "currentValue": current_value,
                "options": translated_opts,
            })
            if entry.get("category") == "mode" and mode_config_id is None:
                mode_config_id = config_id
                current_mode_id = current_value
                if flat_choices:
                    available_modes: list[JsonRecord] = []
                    for choice in flat_choices:
                        mode_entry: JsonRecord = {
                            "id": choice["value"],
                            "name": choice["name"],
                        }
                        if isinstance(cdesc := choice.get("description"), str):
                            mode_entry["description"] = cdesc
                        available_modes.append(mode_entry)
                    modes_state = {
                        "currentModeId": current_value,
                        "availableModes": available_modes,
                    }

    return v1_options, modes_state, mode_config_id, current_mode_id


def _translate_available_commands_to_v1(raw: object) -> list[JsonRecord] | None:
    if not isinstance(raw, list):
        return None
    out: list[JsonRecord] = []
    for cmd in raw:
        if not isinstance(cmd, dict):
            continue
        cmd_type = cmd.get("type")
        if cmd_type is not None and cmd_type != "command":
            continue
        name = cmd.get("name")
        description = cmd.get("description")
        if not isinstance(name, str) or not isinstance(description, str):
            continue
        item: JsonRecord = {"name": name, "description": description}
        raw_input = cmd.get("input")
        if isinstance(raw_input, dict) and isinstance(hint := raw_input.get("hint"), str):
            inp: JsonRecord = {"hint": hint}
            if isinstance(i_meta := raw_input.get("_meta"), dict):
                inp["_meta"] = i_meta
            item["input"] = inp
        if isinstance(meta := cmd.get("_meta"), dict):
            item["_meta"] = meta
        out.append(item)
    return out


def _translate_list_sessions_response_to_v1(result: JsonRecord) -> JsonRecord:
    sessions_out: list[JsonRecord] = []
    if isinstance(raw_sessions := result.get("sessions"), list):
        for entry in raw_sessions:
            if not isinstance(entry, dict):
                continue
            item: JsonRecord = {}
            for key, val in entry.items():
                if val is not None:
                    item[key] = val
            sessions_out.append(item)
    out: JsonRecord = {"sessions": sessions_out}
    if isinstance(next_cursor := result.get("nextCursor"), str):
        out["nextCursor"] = next_cursor
    if isinstance(meta := result.get("_meta"), dict):
        out["_meta"] = meta
    return out


def _translate_content_block_to_v1(block: object) -> JsonRecord | None:
    if not isinstance(block, dict):
        return None
    block_type = block.get("type")
    if block_type == "skill":
        name = block.get("name")
        return {"type": "text", "text": f"/{name}" if isinstance(name, str) else ""}
    if block_type in ("text", "image", "audio", "resource_link", "resource"):
        return {k: v for k, v in block.items() if v is not None}
    return None


def _translate_diff_to_text(diff: JsonRecord) -> str:
    patch = diff.get("patch")
    if isinstance(patch, dict) and isinstance(text := patch.get("text"), str) and text:
        return text
    lines: list[str] = []
    if isinstance(changes := diff.get("changes"), list):
        for change in changes:
            if not isinstance(change, dict):
                continue
            op = change.get("operation")
            path = change.get("path")
            old_path = change.get("oldPath")
            if isinstance(op, str) and isinstance(path, str):
                if isinstance(old_path, str):
                    lines.append(f"{op} {old_path} -> {path}")
                else:
                    lines.append(f"{op} {path}")
    return "\n".join(lines) if lines else "[diff]"


def _render_terminal(term: _TerminalState) -> str:
    parts: list[str] = []
    if term.command:
        parts.append(f"$ {term.command}")
    if term.output_bytes:
        parts.append(term.output_bytes.decode("utf-8", errors="replace"))
    if term.exit_status is not None:
        raw_code = term.exit_status.get("exitCode")
        raw_sig = term.exit_status.get("signal")
        has_code = is_int(raw_code)
        has_sig = isinstance(raw_sig, str) and bool(raw_sig)
        if has_code and has_sig:
            parts.append(f"[exit code: {raw_code}, signal: {raw_sig}]")
        elif has_code:
            parts.append(f"[exit code: {raw_code}]")
        elif has_sig:
            parts.append(f"[signal: {raw_sig}]")
        else:
            parts.append("[exited]")
    return "\n".join(parts) if parts else f"[terminal {term.terminal_id}]"


def _translate_tool_call_status_to_v1(status: object) -> str | None:
    if isinstance(status, str):
        if status in _V1_TOOL_STATUSES:
            return status
        if status == "paused":
            return "in_progress"
        if status == "cancelled":
            return "failed"
    return None


def _translate_tool_call_kind_to_v1(kind: object) -> str | None:
    if isinstance(kind, str):
        return kind if kind in _V1_TOOL_KINDS else "other"
    return None


def _translate_locations_to_v1(raw: object) -> list[JsonRecord]:
    if not isinstance(raw, list):
        return []
    out: list[JsonRecord] = []
    for loc in raw:
        if not isinstance(loc, dict) or not isinstance(path := loc.get("path"), str):
            continue
        item: JsonRecord = {"path": path}
        if is_int(line := loc.get("line")) and line >= 0:
            item["line"] = line
        if isinstance(meta := loc.get("_meta"), dict):
            item["_meta"] = meta
        out.append(item)
    return out


def _translate_plan_update_to_v1(update: JsonRecord) -> JsonRecord | None:
    plan = update.get("plan")
    if not isinstance(plan, dict) or plan.get("type") != "items":
        return None
    raw_entries = plan.get("entries")
    entries: list[JsonRecord] = []
    if isinstance(raw_entries, list):
        for entry in raw_entries:
            if not isinstance(entry, dict) or not isinstance(content := entry.get("content"), str):
                continue
            raw_priority = entry.get("priority")
            priority = (
                raw_priority
                if isinstance(raw_priority, str) and raw_priority in _V1_PLAN_PRIORITIES
                else "medium"
            )
            raw_status = entry.get("status")
            if isinstance(raw_status, str) and raw_status in _V1_PLAN_STATUSES:
                status = raw_status
            elif raw_status == "cancelled":
                status = "completed"
            else:
                status = "pending"
            item: JsonRecord = {
                "content": content,
                "priority": priority,
                "status": status,
            }
            if isinstance(e_meta := entry.get("_meta"), dict):
                item["_meta"] = e_meta
            entries.append(item)
    out: JsonRecord = {"sessionUpdate": "plan", "entries": entries}
    if isinstance(meta := update.get("_meta"), dict):
        out["_meta"] = meta
    return out


def _translate_permission_options_to_v1(raw: object) -> list[JsonRecord]:
    if not isinstance(raw, list):
        return []
    out: list[JsonRecord] = []
    for opt in raw:
        if not isinstance(opt, dict):
            continue
        opt_id = opt.get("optionId")
        name = opt.get("name")
        if not isinstance(opt_id, str) or not isinstance(name, str):
            continue
        raw_kind = opt.get("kind")
        kind = (
            raw_kind
            if isinstance(raw_kind, str) and raw_kind in _V1_PERMISSION_KINDS
            else "reject_once"
        )
        item: JsonRecord = {"optionId": opt_id, "name": name, "kind": kind}
        if isinstance(meta := opt.get("_meta"), dict):
            item["_meta"] = meta
        out.append(item)
    return out


# --- Bidirectional adapter bridge ----------------------------------------------------


class _V1AdapterBridge:
    """Shared protocol state and bidirectional translator for a v2 agent serving v1 clients."""

    def __init__(self) -> None:
        self.mode: CompatMode = "pending"
        self.client_supports_prompt_suggestions = False
        self.in_flight: dict[IdKey, _InFlightRequest] = {}
        self.sessions: dict[str, _SessionState] = {}
        self.child_sessions: dict[str, _ChildSessionState] = {}
        self._perm_seq = 0
        self.write_lock = asyncio.Lock()

    def _get_session(self, session_id: str) -> _SessionState:
        state = self.sessions.get(session_id)
        if state is None:
            state = _SessionState()
            self.sessions[session_id] = state
        return state

    def _get_tool_call(self, session: _SessionState, tool_call_id: str) -> _ToolCallState:
        tc = session.tool_calls.get(tool_call_id)
        if tc is None:
            tc = _ToolCallState(tool_call_id=tool_call_id)
            session.tool_calls[tool_call_id] = tc
        return tc

    def _get_terminal(self, session: _SessionState, terminal_id: str) -> _TerminalState:
        term = session.terminals.get(terminal_id)
        if term is None:
            term = _TerminalState(terminal_id=terminal_id)
            session.terminals[terminal_id] = term
        return term

    def _get_child(self, child_session_id: str, parent_session_id: str) -> _ChildSessionState:
        child = self.child_sessions.get(child_session_id)
        if child is None:
            child = _ChildSessionState(
                child_session_id=child_session_id,
                parent_session_id=parent_session_id,
            )
            self.child_sessions[child_session_id] = child
        return child

    def _unlink_tool_call_refs(self, session: _SessionState, tc: _ToolCallState) -> None:
        for item in tc.items:
            if isinstance(item, _TerminalRefItem):
                refs = session.terminal_tool_calls.get(item.terminal_id)
                if refs is not None:
                    refs.discard(tc.tool_call_id)

    def _convert_tool_call_content_item(
        self,
        session_id: str,
        session: _SessionState,
        tool_call_id: str,
        raw_item: object,
    ) -> _StoredContentItem | None:
        if not isinstance(raw_item, dict):
            return None
        item_type = raw_item.get("type")
        result: _StoredContentItem | None = None
        if item_type == "content":
            if (block := _translate_content_block_to_v1(raw_item.get("content"))) is not None:
                out: JsonRecord = {"type": "content", "content": block}
                if isinstance(meta := raw_item.get("_meta"), dict):
                    out["_meta"] = meta
                result = _StaticContentItem(out)
        elif item_type == "diff":
            text = _translate_diff_to_text(raw_item)
            result = _StaticContentItem({
                "type": "content",
                "content": {"type": "text", "text": text},
            })
        elif item_type == "terminal" and isinstance(tid := raw_item.get("terminalId"), str):
            session.terminal_tool_calls.setdefault(tid, set()).add(tool_call_id)
            result = _TerminalRefItem(tid)
        elif item_type == "session" and isinstance(child_id := raw_item.get("sessionId"), str):
            child = self._get_child(child_id, session_id)
            child.parent_tool_call_id = tool_call_id
            result = _SubagentRefItem(child_id)
        return result

    def _render_tool_call_items(
        self,
        session: _SessionState,
        items: list[_StoredContentItem],
    ) -> list[JsonRecord]:
        rendered: list[JsonRecord] = []
        for item in items:
            if isinstance(item, _StaticContentItem):
                rendered.append(item.item)
            elif isinstance(item, _TerminalRefItem):
                term = self._get_terminal(session, item.terminal_id)
                rendered.append({
                    "type": "content",
                    "content": {"type": "text", "text": _render_terminal(term)},
                })
            elif isinstance(item, _SubagentRefItem):
                child = self.child_sessions.get(item.child_session_id)
                if child is not None and child.text_parts:
                    rendered.append({
                        "type": "content",
                        "content": {"type": "text", "text": "".join(child.text_parts)},
                    })
        return rendered

    # --- Incoming (client -> agent) --------------------------------------------------

    def handle_incoming(
        self,
        msg: JsonRecord,
        raw_frame: bytes,
    ) -> tuple[list[bytes], list[bytes]]:
        """Translate one incoming frame from the client.

        Returns:
            ``(to_agent_frames, immediate_to_client_frames)``.
        """
        if self.mode == "v2":
            return [raw_frame], []

        has_id = "id" in msg
        method = msg.get("method")
        has_method = isinstance(method, str)

        if self.mode == "pending":
            if has_id and has_method and method == "initialize":
                return self._handle_incoming_initialize(msg, raw_frame), []
            return [raw_frame], []

        # mode == "v1"
        if has_id and has_method:
            assert isinstance(method, str)
            return self._handle_incoming_v1_request(msg, raw_frame, method)
        if not has_id and has_method:
            assert isinstance(method, str)
            return self._handle_incoming_v1_notification(msg, raw_frame, method), []
        # Responses to agent->client requests (permission, mcp/message, elicitation) pass through.
        return [raw_frame], []

    def _handle_incoming_initialize(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        key = id_key(msg.get("id"))
        raw_params = msg.get("params")
        if key is None or not isinstance(raw_params, dict):
            return [raw_frame]
        raw_version = raw_params.get("protocolVersion")
        # Keep string versions >= 2 (e.g. "2") untouched so v2 rejects them as -32602.
        if is_protocol_version(raw_version) and raw_version >= V2_PROTOCOL_VERSION:
            self.in_flight[key] = _InFlightInitialize(is_v1=False)
            return [raw_frame]
        coerced = coerce_protocol_version(raw_version)
        if not is_protocol_version(coerced) or coerced >= V2_PROTOCOL_VERSION:
            return [raw_frame]
        v2_params, supports_ps = _translate_initialize_request_to_v2(raw_params)
        self.client_supports_prompt_suggestions = supports_ps
        self.in_flight[key] = _InFlightInitialize(is_v1=True)
        return [encode_frame({**msg, "params": v2_params})]

    def _handle_incoming_v1_request(
        self,
        msg: JsonRecord,
        raw_frame: bytes,
        method: str,
    ) -> tuple[list[bytes], list[bytes]]:
        key = id_key(msg.get("id"))
        if key is None:
            return [raw_frame], []
        raw_params = msg.get("params")
        params: JsonRecord = raw_params if isinstance(raw_params, dict) else {}

        to_agent: list[bytes] = [raw_frame]
        to_client: list[bytes] = []
        match method:
            case "initialize":
                to_agent = self._handle_incoming_initialize(msg, raw_frame)
            case "authenticate":
                to_agent = [encode_frame({**msg, "method": "auth/login"})]
            case "logout":
                to_agent = [encode_frame({**msg, "method": "auth/logout"})]
            case "session/new":
                self.in_flight[key] = _InFlightSessionSetup(method="session/new")
                v2_params = _translate_session_setup_params_to_v2(params)
                to_agent = [encode_frame({**msg, "params": v2_params})]
            case "session/load":
                sid = params.get("sessionId")
                self.in_flight[key] = _InFlightSessionSetup(
                    method="session/load",
                    session_id=sid if isinstance(sid, str) else None,
                )
                v2_params = _translate_session_setup_params_to_v2(
                    params, add_replay_from_start=True
                )
                to_agent = [encode_frame({**msg, "method": "session/resume", "params": v2_params})]
            case "session/resume":
                sid = params.get("sessionId")
                self.in_flight[key] = _InFlightSessionSetup(
                    method="session/resume",
                    session_id=sid if isinstance(sid, str) else None,
                )
                v2_params = _translate_session_setup_params_to_v2(params)
                to_agent = [encode_frame({**msg, "params": v2_params})]
            case "session/fork":
                self.in_flight[key] = _InFlightSessionSetup(method="session/fork")
                v2_params = _translate_session_setup_params_to_v2(params)
                to_agent = [encode_frame({**msg, "params": v2_params})]
            case "session/list":
                self.in_flight[key] = _InFlightSessionList()
            case "session/close":
                if isinstance(sid := params.get("sessionId"), str):
                    self.in_flight[key] = _InFlightSessionClose(session_id=sid)
            case "session/status":
                self.in_flight[key] = _InFlightSessionStatus()
            case "session/options":
                self.in_flight[key] = _InFlightSessionOptions()
            case "session/set_config_option":
                sid = params.get("sessionId")
                self.in_flight[key] = _InFlightSetConfigOption(
                    session_id=sid if isinstance(sid, str) else ""
                )
                v2_params = _translate_set_config_option_params_to_v2(params)
                to_agent = [encode_frame({**msg, "params": v2_params})]
            case "session/set_mode":
                to_agent, to_client = self._handle_incoming_set_mode(msg, key, params)
            case "session/prompt":
                to_agent = self._handle_incoming_prompt(msg, raw_frame, key, params)
        return to_agent, to_client

    def _handle_incoming_set_mode(
        self,
        msg: JsonRecord,
        key: IdKey,
        params: JsonRecord,
    ) -> tuple[list[bytes], list[bytes]]:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        mode_id = params.get("modeId")
        session = self.sessions.get(session_id)
        mode_config_id = session.mode_config_id if session is not None else None
        if mode_config_id is None:
            err_frame = encode_frame({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "error": {
                    "code": METHOD_NOT_FOUND,
                    "message": "Method not found: session/set_mode",
                },
            })
            return [], [err_frame]
        self.in_flight[key] = _InFlightSetMode(session_id=session_id)
        v2_msg: JsonRecord = {
            "jsonrpc": "2.0",
            "id": msg["id"],
            "method": "session/set_config_option",
            "params": {
                "sessionId": session_id,
                "configId": mode_config_id,
                "type": "id",
                "value": mode_id,
            },
        }
        return [encode_frame(v2_msg)], []

    def _handle_incoming_prompt(
        self,
        msg: JsonRecord,
        raw_frame: bytes,
        key: IdKey,
        params: JsonRecord,
    ) -> list[bytes]:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        session = self._get_session(session_id)
        held = _HeldPrompt(client_id=msg["id"], session_id=session_id)
        session.pending_prompts.append(held)
        self.in_flight[key] = _InFlightPrompt(session_id=session_id, held=held)
        return [raw_frame]

    def _handle_incoming_v1_notification(
        self,
        msg: JsonRecord,
        raw_frame: bytes,
        method: str,
    ) -> list[bytes]:
        if method in _V2_CLIENT_NOTIFICATIONS or method.startswith("_"):
            return [raw_frame]
        return []

    # --- Outgoing (agent -> client) --------------------------------------------------

    def handle_outgoing(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        """Translate one outgoing frame from the v2 agent for the client."""
        if self.mode == "v2":
            return [raw_frame]

        has_id = "id" in msg
        has_method = isinstance(msg.get("method"), str)

        if has_id and not has_method:
            return self._handle_outgoing_response(msg, raw_frame)
        if self.mode != "v1":
            return [raw_frame]
        if not has_id and has_method:
            return self._handle_outgoing_notification(msg, raw_frame)
        if has_id and has_method:
            return self._handle_outgoing_request(msg, raw_frame)
        return [raw_frame]

    def _handle_outgoing_response(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        key = id_key(msg.get("id"))
        req = self.in_flight.pop(key, None) if key is not None else None
        if req is None:
            return [raw_frame]

        has_error = "error" in msg and msg["error"] is not None
        out: list[bytes] = [raw_frame]

        match req:
            case _InFlightInitialize(is_v1=is_v1):
                if not has_error:
                    if not is_v1:
                        self.mode = "v2"
                        self.in_flight.clear()
                    else:
                        self.mode = "v1"
                        raw_result = msg.get("result")
                        result: JsonRecord = raw_result if isinstance(raw_result, dict) else {}
                        out = [
                            encode_frame({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": _translate_initialize_response_to_v1(result),
                            })
                        ]

            case _InFlightPrompt(session_id=session_id, held=held):
                if has_error:
                    session = self.sessions.get(session_id)
                    if session is not None:
                        with contextlib.suppress(ValueError):
                            session.pending_prompts.remove(held)
                    if not held.answered:
                        held.answered = True
                    else:
                        out = []
                else:
                    # v2 prompt ack ({messageId}) is suppressed; v1 prompt answers on idle.
                    held.accepted = True
                    out = []

            case _ if has_error:
                pass

            case _InFlightSessionSetup():
                out = self._handle_outgoing_session_setup_response(msg, req)

            case _InFlightSessionOptions():
                raw_result = msg.get("result")
                result = raw_result if isinstance(raw_result, dict) else {}
                v1_opts, modes_state, _, _ = _translate_config_options_to_v1(
                    result.get("configOptions")
                )
                v1_res: JsonRecord = {}
                if "configOptions" in result:
                    v1_res["configOptions"] = v1_opts
                if modes_state is not None:
                    v1_res["modes"] = modes_state
                if isinstance(meta := result.get("_meta"), dict):
                    v1_res["_meta"] = meta
                out = [encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_res})]

            case _InFlightSessionStatus():
                raw_result = msg.get("result")
                result = raw_result if isinstance(raw_result, dict) else {}
                v1_res = {k: v for k, v in result.items() if k != "state"}
                out = [encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_res})]

            case _InFlightSessionList():
                raw_result = msg.get("result")
                result = raw_result if isinstance(raw_result, dict) else {}
                out = [
                    encode_frame({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": _translate_list_sessions_response_to_v1(result),
                    })
                ]

            case _InFlightSessionClose(session_id=session_id):
                out = self._handle_outgoing_session_close_response(session_id, raw_frame)

            case _InFlightSetConfigOption(session_id=session_id):
                raw_result = msg.get("result")
                result = raw_result if isinstance(raw_result, dict) else {}
                v1_opts, _, mode_cid, cur_mode = _translate_config_options_to_v1(
                    result.get("configOptions")
                )
                if session_id and mode_cid is not None:
                    session = self._get_session(session_id)
                    session.mode_config_id = mode_cid
                    session.last_mode_id = cur_mode
                v1_res = {"configOptions": v1_opts}
                if isinstance(meta := result.get("_meta"), dict):
                    v1_res["_meta"] = meta
                out = [encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_res})]

            case _InFlightSetMode(session_id=session_id):
                raw_result = msg.get("result")
                result = raw_result if isinstance(raw_result, dict) else {}
                _, _, mode_cid, cur_mode = _translate_config_options_to_v1(
                    result.get("configOptions")
                )
                if session_id and mode_cid is not None:
                    session = self._get_session(session_id)
                    session.mode_config_id = mode_cid
                    session.last_mode_id = cur_mode
                v1_res = {}
                if isinstance(meta := result.get("_meta"), dict):
                    v1_res["_meta"] = meta
                out = [encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_res})]

        return out

    def _handle_outgoing_session_close_response(
        self,
        session_id: str,
        raw_frame: bytes,
    ) -> list[bytes]:
        frames: list[bytes] = []
        if (session := self.sessions.pop(session_id, None)) is not None:
            while session.pending_prompts:
                pending = session.pending_prompts.popleft()
                if not pending.answered:
                    pending.answered = True
                    frames.append(
                        encode_frame({
                            "jsonrpc": "2.0",
                            "id": pending.client_id,
                            "result": {"stopReason": "cancelled"},
                        })
                    )
        for cid, child in list(self.child_sessions.items()):
            if child.parent_session_id == session_id:
                del self.child_sessions[cid]
        frames.append(raw_frame)
        return frames

    def _handle_outgoing_session_setup_response(
        self,
        msg: JsonRecord,
        req: _InFlightSessionSetup,
    ) -> list[bytes]:
        raw_result = msg.get("result")
        result: JsonRecord = raw_result if isinstance(raw_result, dict) else {}
        if req.method in ("session/load", "session/resume"):
            session_id = req.session_id or ""
        else:
            raw_sid = result.get("sessionId")
            session_id = raw_sid if isinstance(raw_sid, str) else ""

        v1_opts, modes_state, mode_cid, cur_mode = _translate_config_options_to_v1(
            result.get("configOptions")
        )
        if session_id:
            session = self._get_session(session_id)
            if mode_cid is not None:
                session.mode_config_id = mode_cid
                session.last_mode_id = cur_mode

        v1_result: JsonRecord = {}
        if req.method in ("session/new", "session/fork"):
            v1_result["sessionId"] = session_id
        if "configOptions" in result:
            v1_result["configOptions"] = v1_opts
        if modes_state is not None:
            v1_result["modes"] = modes_state
        if isinstance(meta := result.get("_meta"), dict):
            v1_result["_meta"] = meta

        frames = [encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_result})]

        # v1 setup responses do not carry availableCommands; deliver via session/update.
        if (
            session_id
            and (cmds := _translate_available_commands_to_v1(result.get("availableCommands")))
            is not None
        ):
            frames.append(
                self._encode_session_update(
                    session_id,
                    {"sessionUpdate": "available_commands_update", "availableCommands": cmds},
                )
            )
        return frames

    def _encode_session_update(self, session_id: str, update: JsonRecord) -> bytes:
        return encode_frame({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        })

    def _handle_outgoing_notification(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        method = msg.get("method")
        if method == "session/update":
            params = msg.get("params")
            if (
                isinstance(params, dict)
                and isinstance(session_id := params.get("sessionId"), str)
                and isinstance(update := params.get("update"), dict)
            ):
                return self._translate_session_update(session_id, update)
            return []
        # elicitation/complete, auth/status_update, mcp/message, $/cancel_request, _ext pass through
        return [raw_frame]

    def _translate_session_update(self, session_id: str, update: JsonRecord) -> list[bytes]:
        # Child-session updates are folded into the parent tool call or dropped.
        if (child := self.child_sessions.get(session_id)) is not None:
            return self._translate_child_session_update(child, update)

        session = self._get_session(session_id)
        kind = update.get("sessionUpdate")
        frames: list[bytes] = []

        match kind:
            case "agent_message_chunk" | "agent_thought_chunk" | "user_message_chunk":
                frames = self._translate_chunk_update(session_id, session, update)
            case "agent_message" | "agent_thought" | "user_message":
                frames = self._translate_message_upsert(session_id, session, update)
            case "state_update":
                frames = self._translate_state_update(session, update)
            case "tool_call_update":
                frames = self._translate_tool_call_update(session_id, session, update)
            case "tool_call_content_chunk":
                frames = self._translate_tool_call_content_chunk(session_id, session, update)
            case "terminal_update":
                frames = self._translate_terminal_update(session_id, session, update)
            case "terminal_output_chunk":
                frames = self._translate_terminal_output_chunk(session_id, session, update)
            case "subagent_update":
                frames = self._translate_subagent_update(session_id, update)
            case "plan_update":
                if (v1_plan := _translate_plan_update_to_v1(update)) is not None:
                    frames = [self._encode_session_update(session_id, v1_plan)]
            case "available_commands_update":
                cmds = _translate_available_commands_to_v1(update.get("availableCommands")) or []
                v1_upd: JsonRecord = {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": cmds,
                }
                if isinstance(meta := update.get("_meta"), dict):
                    v1_upd["_meta"] = meta
                frames = [self._encode_session_update(session_id, v1_upd)]
            case "config_option_update":
                frames = self._translate_config_option_update(session_id, session, update)
            case "usage_update":
                v1_usage = {k: v for k, v in update.items() if v is not None}
                frames = [self._encode_session_update(session_id, v1_usage)]
            case "session_info_update":
                v1_info = {k: v for k, v in update.items() if v is not None}
                frames = [self._encode_session_update(session_id, v1_info)]
            case "prompt_suggestions_update" if self.client_supports_prompt_suggestions:
                frames = [self._encode_session_update(session_id, update)]
            case _:
                # replay_complete, plan_removed, session_message, session_message_chunk,
                # cursor_update, notice, compaction_update, compaction_summary_chunk,
                # unadvertised prompt_suggestions_update, and unknown updates are dropped.
                pass

        return frames

    def _translate_chunk_update(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        block = _translate_content_block_to_v1(update.get("content"))
        if block is None:
            return []
        if isinstance(mid := update.get("messageId"), str):
            session.streamed_message_ids.add(mid)
        out: JsonRecord = {
            "sessionUpdate": update["sessionUpdate"],
            "content": block,
        }
        if isinstance(mid := update.get("messageId"), str):
            out["messageId"] = mid
        if isinstance(meta := update.get("_meta"), dict):
            out["_meta"] = meta
        return [self._encode_session_update(session_id, out)]

    def _translate_message_upsert(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        mid = update.get("messageId")
        if isinstance(mid, str) and mid in session.streamed_message_ids:
            return []
        raw_content = update.get("content")
        if not isinstance(raw_content, list) or not raw_content:
            return []
        chunk_kind = f"{update['sessionUpdate']}_chunk"
        frames: list[bytes] = []
        for raw_block in raw_content:
            block = _translate_content_block_to_v1(raw_block)
            if block is None:
                continue
            out: JsonRecord = {"sessionUpdate": chunk_kind, "content": block}
            if isinstance(mid, str):
                out["messageId"] = mid
            if isinstance(meta := update.get("_meta"), dict):
                out["_meta"] = meta
            frames.append(self._encode_session_update(session_id, out))
        if frames and isinstance(mid, str):
            session.streamed_message_ids.add(mid)
        return frames

    def _translate_state_update(
        self,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        if update.get("state") != "idle" or not session.pending_prompts:
            return []
        # `idle` means no foreground work is left: every prompt the agent accepted
        # before it is done, whether it got a turn of its own (queued) or was folded
        # into the running one (steered). Prompts not accepted yet stay held.
        done = [held for held in session.pending_prompts if held.accepted]
        session.pending_prompts = deque(h for h in session.pending_prompts if not h.accepted)
        frames: list[bytes] = []
        for held in done:
            if not held.answered:
                held.answered = True
                frames.append(self._prompt_answer(held, update))
        return frames

    def _prompt_answer(self, held: _HeldPrompt, update: JsonRecord) -> bytes:
        stop_reason = update.get("stopReason")
        raw_error = update.get("error")
        if stop_reason == "error" or isinstance(raw_error, dict):
            if isinstance(raw_error, dict):
                raw_code = raw_error.get("code")
                code = raw_code if is_int(raw_code) else INTERNAL_ERROR
                raw_message = raw_error.get("message")
                message = raw_message if isinstance(raw_message, str) else "Agent error"
                err_obj: JsonRecord = {"code": code, "message": message}
                if "data" in raw_error and raw_error["data"] is not None:
                    err_obj["data"] = raw_error["data"]
            else:
                err_obj = {"code": INTERNAL_ERROR, "message": "Prompt failed"}
            return encode_frame({"jsonrpc": "2.0", "id": held.client_id, "error": err_obj})

        v1_stop = (
            stop_reason
            if isinstance(stop_reason, str) and stop_reason in _V1_STOP_REASONS
            else "end_turn"
        )
        result: JsonRecord = {"stopReason": v1_stop}
        if (usage := normalize_usage(update.get("usage"))) is not None:
            result["usage"] = usage
        return encode_frame({"jsonrpc": "2.0", "id": held.client_id, "result": result})

    def _translate_tool_call_update(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        tool_call_id = update.get("toolCallId")
        if not isinstance(tool_call_id, str):
            return []
        tc = self._get_tool_call(session, tool_call_id)
        is_first = not tc.started
        tc.started = True

        v1_update: JsonRecord = {
            "sessionUpdate": "tool_call" if is_first else "tool_call_update",
            "toolCallId": tool_call_id,
        }

        if "title" in update and isinstance(title := update["title"], str):
            tc.title = title
            v1_update["title"] = title
        if "name" in update and isinstance(name := update["name"], str):
            v1_update["name"] = name
        if "kind" in update and (v1_kind := _translate_tool_call_kind_to_v1(update["kind"])):
            v1_update["kind"] = v1_kind
        if "status" in update:
            if update["status"] is None:
                v1_update["status"] = "pending"
            elif v1_status := _translate_tool_call_status_to_v1(update["status"]):
                v1_update["status"] = v1_status
        if "locations" in update:
            if update["locations"] is None:
                v1_update["locations"] = []
            elif isinstance(update["locations"], list):
                v1_update["locations"] = _translate_locations_to_v1(update["locations"])
        if "rawInput" in update and update["rawInput"] is not None:
            v1_update["rawInput"] = update["rawInput"]
        if "rawOutput" in update and update["rawOutput"] is not None:
            v1_update["rawOutput"] = update["rawOutput"]

        linked_child_title: str | None = None
        if "content" in update:
            self._unlink_tool_call_refs(session, tc)
            raw_content = update["content"]
            if raw_content is None:
                tc.items = []
                v1_update["content"] = []
            elif isinstance(raw_content, list):
                new_items: list[_StoredContentItem] = []
                for raw_item in raw_content:
                    stored = self._convert_tool_call_content_item(
                        session_id, session, tool_call_id, raw_item
                    )
                    if stored is not None:
                        new_items.append(stored)
                        if isinstance(stored, _SubagentRefItem):
                            child = self.child_sessions.get(stored.child_session_id)
                            if child is not None and child.title and linked_child_title is None:
                                linked_child_title = child.title
                tc.items = new_items
                rendered = self._render_tool_call_items(session, tc.items)
                if rendered or not new_items:
                    v1_update["content"] = rendered

        if isinstance(meta := update.get("_meta"), dict):
            v1_update["_meta"] = meta

        if is_first and "title" not in v1_update:
            fallback_title = (
                linked_child_title
                or tc.title
                or (v1_update["name"] if isinstance(v1_update.get("name"), str) else None)
                or tool_call_id
            )
            tc.title = fallback_title
            v1_update["title"] = fallback_title
        elif not is_first and set(v1_update) == {"sessionUpdate", "toolCallId"}:
            # Pure v2-only patch (e.g. capabilities-only update) has no v1 fields to emit.
            return []

        return [self._encode_session_update(session_id, v1_update)]

    def _translate_tool_call_content_chunk(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        tool_call_id = update.get("toolCallId")
        if not isinstance(tool_call_id, str):
            return []
        tc = self._get_tool_call(session, tool_call_id)
        stored = self._convert_tool_call_content_item(
            session_id, session, tool_call_id, update.get("content")
        )
        if stored is None:
            return []
        tc.items.append(stored)
        rendered = self._render_tool_call_items(session, tc.items)

        is_first = not tc.started
        tc.started = True
        if is_first:
            title = tc.title or tool_call_id
            tc.title = title
            v1_update: JsonRecord = {
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                "title": title,
                "content": rendered,
            }
        else:
            if not rendered and isinstance(stored, _SubagentRefItem):
                # Subagent reference with no streamed text yet; update if child has title.
                child = self.child_sessions.get(stored.child_session_id)
                if child is not None and child.title:
                    tc.title = child.title
                    return [
                        self._encode_session_update(
                            session_id,
                            {
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": tool_call_id,
                                "title": child.title,
                            },
                        )
                    ]
                return []
            v1_update = {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "content": rendered,
            }
        if isinstance(meta := update.get("_meta"), dict):
            v1_update["_meta"] = meta
        return [self._encode_session_update(session_id, v1_update)]

    def _emit_terminal_tool_call_updates(
        self,
        session_id: str,
        session: _SessionState,
        terminal_id: str,
    ) -> list[bytes]:
        refs = session.terminal_tool_calls.get(terminal_id)
        if not refs:
            return []
        frames: list[bytes] = []
        for tool_call_id in sorted(refs):
            tc = session.tool_calls.get(tool_call_id)
            if tc is None or not tc.started:
                continue
            frames.append(
                self._encode_session_update(
                    session_id,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": tool_call_id,
                        "content": self._render_tool_call_items(session, tc.items),
                    },
                )
            )
        return frames

    def _translate_terminal_update(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        terminal_id = update.get("terminalId")
        if not isinstance(terminal_id, str):
            return []
        term = self._get_terminal(session, terminal_id)
        if "command" in update:
            term.command = update["command"] if isinstance(update["command"], str) else None
        if "cwd" in update:
            term.cwd = update["cwd"] if isinstance(update["cwd"], str) else None
        if "output" in update:
            raw_out = update["output"]
            if raw_out is None:
                term.output_bytes.clear()
            elif isinstance(raw_out, dict) and isinstance(data := raw_out.get("data"), str):
                with contextlib.suppress(ValueError):
                    term.output_bytes = bytearray(base64.b64decode(data))
        if "exitStatus" in update:
            raw_exit = update["exitStatus"]
            term.exit_status = dict(raw_exit) if isinstance(raw_exit, dict) else None
        return self._emit_terminal_tool_call_updates(session_id, session, terminal_id)

    def _translate_terminal_output_chunk(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        terminal_id = update.get("terminalId")
        data = update.get("data")
        if not isinstance(terminal_id, str) or not isinstance(data, str):
            return []
        term = self._get_terminal(session, terminal_id)
        try:
            term.output_bytes.extend(base64.b64decode(data))
        except ValueError:
            return []
        return self._emit_terminal_tool_call_updates(session_id, session, terminal_id)

    def _translate_subagent_update(
        self,
        parent_session_id: str,
        update: JsonRecord,
    ) -> list[bytes]:
        child_id = update.get("sessionId")
        if not isinstance(child_id, str):
            return []
        child = self._get_child(child_id, parent_session_id)
        title_changed = False
        if "title" in update:
            raw_title = update["title"]
            if isinstance(raw_title, str) and raw_title:
                child.title = raw_title
                title_changed = True
            elif raw_title is None:
                child.title = None
        if title_changed and child.parent_tool_call_id is not None and child.title is not None:
            parent = self._get_session(child.parent_session_id)
            tc = parent.tool_calls.get(child.parent_tool_call_id)
            if tc is not None and tc.started:
                tc.title = child.title
                v1_upd: JsonRecord = {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc.tool_call_id,
                    "title": child.title,
                }
                if child.text_parts:
                    v1_upd["content"] = self._render_tool_call_items(parent, tc.items)
                return [self._encode_session_update(child.parent_session_id, v1_upd)]
        return []

    def _translate_child_session_update(
        self,
        child: _ChildSessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        kind = update.get("sessionUpdate")
        appended = False
        if kind == "agent_message_chunk":
            content = update.get("content")
            if (
                isinstance(content, dict)
                and content.get("type") == "text"
                and isinstance(text := content.get("text"), str)
                and text
            ):
                if isinstance(mid := update.get("messageId"), str):
                    child.streamed_message_ids.add(mid)
                child.text_parts.append(text)
                appended = True
        elif kind == "agent_message":
            mid = update.get("messageId")
            if not (isinstance(mid, str) and mid in child.streamed_message_ids):
                raw_content = update.get("content")
                if isinstance(raw_content, list):
                    for block in raw_content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "text"
                            and isinstance(text := block.get("text"), str)
                            and text
                        ):
                            child.text_parts.append(text)
                            appended = True
                    if appended and isinstance(mid, str):
                        child.streamed_message_ids.add(mid)

        if not appended or child.parent_tool_call_id is None:
            return []
        parent = self._get_session(child.parent_session_id)
        tc = parent.tool_calls.get(child.parent_tool_call_id)
        if tc is None or not tc.started:
            return []
        return [
            self._encode_session_update(
                child.parent_session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc.tool_call_id,
                    "content": self._render_tool_call_items(parent, tc.items),
                },
            )
        ]

    def _translate_config_option_update(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        v1_opts, _, mode_cid, cur_mode = _translate_config_options_to_v1(
            update.get("configOptions")
        )
        v1_upd: JsonRecord = {
            "sessionUpdate": "config_option_update",
            "configOptions": v1_opts,
        }
        if isinstance(meta := update.get("_meta"), dict):
            v1_upd["_meta"] = meta
        frames = [self._encode_session_update(session_id, v1_upd)]
        if mode_cid is not None and cur_mode is not None:
            session.mode_config_id = mode_cid
            session.last_mode_id = cur_mode
            frames.append(
                self._encode_session_update(
                    session_id,
                    {"sessionUpdate": "current_mode_update", "currentModeId": cur_mode},
                )
            )
        return frames

    def _handle_outgoing_request(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        if msg.get("method") == "session/request_permission" and isinstance(
            params := msg.get("params"), dict
        ):
            return [self._translate_permission_request(msg, params)]
        # mcp/message, elicitation/create, _ext pass through
        return [raw_frame]

    def _translate_permission_request(self, msg: JsonRecord, params: JsonRecord) -> bytes:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        if (child := self.child_sessions.get(session_id)) is not None:
            session_id = child.parent_session_id
        session = self._get_session(session_id)

        raw_title = params.get("title")
        perm_title = (
            raw_title if isinstance(raw_title, str) and raw_title else "Permission required"
        )
        subject = params.get("subject")

        self._perm_seq += 1
        synth_tc_id = f"perm-{self._perm_seq}"

        tool_call: JsonRecord
        if (
            isinstance(subject, dict)
            and subject.get("type") == "tool_call"
            and isinstance(raw_tc := subject.get("toolCall"), dict)
        ):
            raw_tcid = raw_tc.get("toolCallId")
            tc_id = raw_tcid if isinstance(raw_tcid, str) and raw_tcid else synth_tc_id
            tool_call = {"toolCallId": tc_id}
            if isinstance(t := raw_tc.get("title"), str) and t:
                tool_call["title"] = t
            else:
                tool_call["title"] = perm_title
            if isinstance(name := raw_tc.get("name"), str):
                tool_call["name"] = name
            if v1_kind := _translate_tool_call_kind_to_v1(raw_tc.get("kind")):
                tool_call["kind"] = v1_kind
            if v1_status := _translate_tool_call_status_to_v1(raw_tc.get("status")):
                tool_call["status"] = v1_status
            if isinstance(raw_locs := raw_tc.get("locations"), list):
                tool_call["locations"] = _translate_locations_to_v1(raw_locs)
            if raw_tc.get("rawInput") is not None:
                tool_call["rawInput"] = raw_tc["rawInput"]
            if raw_tc.get("rawOutput") is not None:
                tool_call["rawOutput"] = raw_tc["rawOutput"]
            if isinstance(raw_content := raw_tc.get("content"), list):
                items = [
                    stored
                    for raw_item in raw_content
                    if (
                        stored := self._convert_tool_call_content_item(
                            session_id, session, tc_id, raw_item
                        )
                    )
                    is not None
                ]
                tool_call["content"] = self._render_tool_call_items(session, items)
            if isinstance(tc_meta := raw_tc.get("_meta"), dict):
                tool_call["_meta"] = tc_meta
        elif isinstance(subject, dict) and subject.get("type") == "command":
            raw_cmd = subject.get("command")
            command = raw_cmd if isinstance(raw_cmd, str) and raw_cmd else perm_title
            raw_tcid = subject.get("toolCallId")
            tc_id = raw_tcid if isinstance(raw_tcid, str) and raw_tcid else synth_tc_id
            tool_call = {
                "toolCallId": tc_id,
                "title": command,
                "kind": "execute",
                "content": [{"type": "content", "content": {"type": "text", "text": command}}],
            }
            if isinstance(cwd := subject.get("cwd"), str):
                tool_call["rawInput"] = {"command": command, "cwd": cwd}
        else:
            tool_call = {
                "toolCallId": synth_tc_id,
                "title": perm_title,
                "kind": "other",
            }
            if isinstance(desc := params.get("description"), str) and desc:
                tool_call["content"] = [
                    {"type": "content", "content": {"type": "text", "text": desc}}
                ]

        v1_params: JsonRecord = {
            "sessionId": session_id,
            "options": _translate_permission_options_to_v1(params.get("options")),
            "toolCall": tool_call,
        }
        if isinstance(meta := params.get("_meta"), dict):
            v1_params["_meta"] = meta
        return encode_frame({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "method": msg["method"],
            "params": v1_params,
        })


# --- Byte stream wrappers ------------------------------------------------------------


class _V1AdapterWriter(ByteSendStream):
    """Wraps a ``ByteSendStream`` to translate outgoing v2 agent frames for a v1 client."""

    def __init__(self, inner: ByteSendStream, bridge: _V1AdapterBridge) -> None:
        self._inner = inner
        self._bridge = bridge
        self._pending: list[bytes] = []

    async def send(self, item: bytes) -> None:
        if self._bridge.mode == "v2" and not self._pending:
            await self._inner.send(item)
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
            await self._inner.send(raw_line)
            return
        msg = try_decode_dict(frame)
        if msg is None:
            async with self._bridge.write_lock:
                await self._inner.send(raw_line)
            return
        outgoing = self._bridge.handle_outgoing(msg, raw_line)
        if not outgoing:
            return
        async with self._bridge.write_lock:
            for out_frame in outgoing:
                await self._inner.send(out_frame)

    async def aclose(self) -> None:
        await self._inner.aclose()


class _V1AdapterReader(ByteReceiveStream):
    """Wraps a ``ByteReceiveStream`` to translate incoming v1 client frames for a v2 agent."""

    def __init__(
        self,
        inner: ByteReceiveStream,
        writer_inner: ByteSendStream,
        bridge: _V1AdapterBridge,
    ) -> None:
        self._inner = inner
        self._writer_inner = writer_inner
        self._bridge = bridge
        self._in_pending: list[bytes] = []
        self._to_agent: deque[bytes] = deque()
        self._eof = False
        self._closed = False

    def _pop_to_agent(self, max_bytes: int) -> bytes:
        data = self._to_agent.popleft()
        if len(data) > max_bytes:
            self._to_agent.appendleft(data[max_bytes:])
            data = data[:max_bytes]
        return data

    async def _process_incoming_frame(self, frame: bytes, *, newline: bool) -> None:
        raw_frame = frame + (b"\n" if newline else b"")
        msg = try_decode_dict(frame)
        if msg is None:
            if raw_frame:
                self._to_agent.append(raw_frame)
            return
        to_agent, to_client = self._bridge.handle_incoming(msg, raw_frame)
        self._to_agent.extend(to_agent)
        if to_client:
            async with self._bridge.write_lock:
                for out_frame in to_client:
                    await self._writer_inner.send(out_frame)

    async def _feed_chunk(self, chunk: bytes) -> None:
        if self._bridge.mode == "v2":
            if self._in_pending:
                self._in_pending.append(chunk)
                self._to_agent.append(b"".join(self._in_pending))
                self._in_pending.clear()
            else:
                self._to_agent.append(chunk)
            return
        if b"\n" not in chunk:
            self._in_pending.append(chunk)
            return
        first, *rest = chunk.split(b"\n")
        self._in_pending.append(first)
        await self._process_incoming_frame(b"".join(self._in_pending), newline=True)
        self._in_pending.clear()
        *complete, last = rest
        for idx, frame in enumerate(complete):
            if self._bridge.mode == "v2":
                tail = b"\n".join([*complete[idx:], last])
                if tail:
                    self._to_agent.append(tail)
                return
            await self._process_incoming_frame(frame, newline=True)
        if last:
            if self._bridge.mode == "v2":
                self._to_agent.append(last)
            else:
                self._in_pending.append(last)

    async def receive(self, max_bytes: int = 65536) -> bytes:
        if self._closed:
            raise anyio.ClosedResourceError

        while True:
            if self._to_agent:
                return self._pop_to_agent(max_bytes)

            if self._bridge.mode == "v2" and not self._in_pending and not self._eof:
                return await self._inner.receive(max_bytes)

            if self._eof:
                if self._in_pending:
                    trailing = b"".join(self._in_pending)
                    self._in_pending.clear()
                    await self._process_incoming_frame(trailing, newline=False)
                    if self._to_agent:
                        return self._pop_to_agent(max_bytes)
                raise anyio.EndOfStream

            try:
                chunk = await self._inner.receive(max_bytes)
            except anyio.EndOfStream:
                self._eof = True
                continue
            await self._feed_chunk(chunk)

    async def aclose(self) -> None:
        self._closed = True
        await self._inner.aclose()


def _wrap_v1_client_with_bridge(
    writer: ByteSendStream,
    reader: ByteReceiveStream,
) -> tuple[ByteSendStream, ByteReceiveStream, _V1AdapterBridge]:
    bridge = _V1AdapterBridge()
    return _V1AdapterWriter(writer, bridge), _V1AdapterReader(reader, writer, bridge), bridge


def wrap_v1_client(
    writer: ByteSendStream,
    reader: ByteReceiveStream,
) -> tuple[ByteSendStream, ByteReceiveStream]:
    """Wrap client byte streams so a v2 agent can transparently serve v1 clients.

    The returned ``(writer, reader)`` pair plugs directly into
    :class:`~aclientp.v2.agent.AgentSideConnection`::

        conn = AgentSideConnection(MyV2Agent, *wrap_v1_client(writer, reader))

    Works over every transport ``aclientp`` exposes as newline-delimited JSON
    byte streams (stdio, WebSocket, Streamable HTTP, and in-memory streams).
    Once a client completes ``initialize`` with ``protocolVersion >= 2``, both
    streams switch to zero-overhead pass-through.

    Args:
        writer: Stream carrying outgoing JSON-RPC frames to the client.
        reader: Stream carrying incoming JSON-RPC frames from the client.

    Returns:
        Wrapped ``(writer, reader)`` byte streams.
    """
    wrapped_writer, wrapped_reader, _ = _wrap_v1_client_with_bridge(writer, reader)
    return wrapped_writer, wrapped_reader


__all__ = ["wrap_v1_client"]
