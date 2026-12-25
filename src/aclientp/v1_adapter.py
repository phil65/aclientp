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
    queued behind it alike. A prompt not accepted yet waits for the next ``idle``,
    unless work started after it was forwarded and ended before its ack (v2 allows a
    prompt's work to end before its response): then the ack answers it with that
    ``idle``. A prompt the agent cancelled before insertion (``-32800``, after
    ``session/cancel``) is answered with the ``cancelled`` stop reason, as v1 requires.

    A v1 client can also cancel the request itself (``$/cancel_request``), which stops the
    turn of a v1 agent. For the v2 agent, the request of an accepted prompt is over: it gets
    a ``session/cancel`` instead, once no other prompt of the client waits in the session.

User messages:
    A v2 agent reports every inserted prompt as a user message, the client's own
    included, while a v1 client shows its own prompts itself. So the echo of its own
    prompts is dropped; user messages of others (another client of the same session, the
    agent) and those of a ``session/load`` replay reach it as ``user_message_chunk``.
    Which message is the echo only the prompt's response tells (``messageId``), and it
    comes after the message. So while a prompt has no response yet, user messages are held
    back. If the agent goes on first (output, a permission request), they are sent before
    that, except for one with the text of a waiting prompt: that one waits for the
    response.

Dropped v2 ``session/update`` variants (no baseline v1 equivalent):
    - ``state_update`` (``running``, ``requires_action``, ``unknown``, custom
      states, and ``idle`` when no v1 prompt is held for the session)
    - ``replay_complete``
    - ``plan_update`` with non-``"items"`` plans (e.g. ``markdown``) and
      ``plan_removed``
    - ``subagent_update`` (folded into the parent tool call's title; update
      itself dropped) and child-session updates other than
      ``agent_message_chunk`` / ``agent_message``, ``agent_thought_chunk`` /
      ``agent_thought``, and ``tool_call_update`` start/end lines (folded into
      the parent tool call, or into the parent session as
      ``agent_message_chunk`` text when no parent tool call references the child).
      Child sessions of a child session are folded in the same way: into the tool call
      that has the text of the outer one, or into the session that the client knows
    - ``session_message`` and ``session_message_chunk``
    - ``cursor_update`` and ``session_rewound`` (a v1 client gets no cursors here, so
      its ``session.cursors`` capability is not passed on; rewind is v2-only)
    - ``compaction_summary_chunk`` (``compaction_update`` lifecycle transitions
      and ``notice`` updates are rendered as ``agent_message_chunk`` text)
    - ``prompt_suggestions_update`` (dropped unless the v1 client advertised
      ``clientCapabilities.session.promptSuggestions``)
    - ``token_usage`` (dropped unless the v1 client advertised
      ``clientCapabilities.session.tokenUsage``; v2 has no capability for it). A child
      session's ``token_usage`` is reported on its parent session.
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
import re
import time
from typing import TYPE_CHECKING, Any

import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream


if TYPE_CHECKING:
    from collections.abc import Callable

from aclientp._v1_common import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    REQUEST_CANCELLED,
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

_NO_OUTPUT = frozenset({
    "user_message",
    "user_message_chunk",
    "state_update",
    "session_info_update",
    "available_commands_update",
    "config_option_update",
    "prompt_suggestions_update",
    "usage_update",
    "token_usage",
})
"""Updates that are no output of the agent's work."""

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
    history: _History | None = None
    """What a ``session/load`` made the adapter forget, for the case that it is refused."""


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
    prompt: Any = None
    """The prompt's content blocks, to recognize the agent's echo of it."""
    answered: bool = False
    accepted: bool = False
    """The v2 agent answered the prompt: its message is part of the session's work."""
    cancelled: bool = False
    """The client cancelled the request."""
    work_seen: bool = False
    """A ``running`` / ``requires_action`` state arrived after the prompt was forwarded."""
    early_idle: JsonRecord | None = None
    """An ``idle`` that ended work started after forwarding, seen before the ack.

    v2 lets a prompt's work end (even fail) before its response is sent; such an ``idle``
    answers the prompt once the ack arrives, unless new work starts in between."""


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


SNAPSHOT_INTERVAL_SECONDS = 0.15
"""Minimum interval between repeated full-snapshot ``tool_call_update`` frames."""

CLOSE_FLUSH_SECONDS = 1.0
"""How long closing waits for snapshots that are still to be sent."""

MAX_TERMINAL_OUTPUT_BYTES = 64 * 1024
"""Maximum terminal output retained per terminal for v1 snapshot rendering (tail)."""

MAX_SUBAGENT_TEXT_CHARS = 64 * 1024
"""Maximum subagent text retained per parent tool call for v1 snapshot rendering (tail)."""

_TRUNCATED_PREFIX = "[... output truncated ...]\n"
_UTF8_CONT_MASK = 0xC0
_UTF8_CONT_VALUE = 0x80


@dataclass(slots=True)
class _ToolCallState:
    tool_call_id: str
    started: bool = False
    title: str | None = None
    items: list[_StoredContentItem] = field(default_factory=list)
    last_snapshot_at: float | None = None
    snapshot_dirty: bool = False


@dataclass(slots=True)
class _TerminalState:
    terminal_id: str
    command: str | None = None
    cwd: str | None = None
    output_bytes: bytearray = field(default_factory=bytearray)
    output_truncated: bool = False
    exit_status: JsonRecord | None = None

    def append_output(self, data: bytes, max_bytes: int) -> None:
        if not data:
            return
        if len(data) >= max_bytes:
            self.output_bytes = bytearray(data[-max_bytes:])
            self.output_truncated = True
        else:
            self.output_bytes.extend(data)
            if len(self.output_bytes) > max_bytes:
                del self.output_bytes[:-max_bytes]
                self.output_truncated = True
        if self.output_truncated:
            trim = 0
            while (
                trim < len(self.output_bytes)
                and (self.output_bytes[trim] & _UTF8_CONT_MASK) == _UTF8_CONT_VALUE
            ):
                trim += 1
            if trim:
                del self.output_bytes[:trim]

    def set_output(self, data: bytes, max_bytes: int) -> None:
        self.output_bytes.clear()
        self.output_truncated = False
        self.append_output(data, max_bytes)


_CHILD_TOOL_END_PREFIXES: dict[str, str] = {
    "completed": "✅",
    "failed": "❌",
    "cancelled": "❌",
}


@dataclass(slots=True)
class _ChildToolCallState:
    title: str
    ended: bool = False


@dataclass(slots=True)
class _ChildSessionState:
    child_session_id: str
    parent_session_id: str
    parent_tool_call_id: str | None = None
    title: str | None = None
    text_parts: deque[str] = field(default_factory=deque)
    text_len: int = 0
    text_truncated: bool = False
    streamed_message_ids: set[str] = field(default_factory=set)
    tool_calls: dict[str, _ChildToolCallState] = field(default_factory=dict)
    in_thought: bool = False
    thought_line_open: bool = False
    writer: str | None = None
    """The session the last text is from: this one, or a child of it."""

    def _append_text(self, delta: str, max_chars: int) -> None:
        if not delta:
            return
        self.text_parts.append(delta)
        self.text_len += len(delta)
        if self.text_len > max_chars:
            self.text_truncated = True
            excess = self.text_len - max_chars
            while self.text_parts and excess > 0:
                head = self.text_parts[0]
                if len(head) <= excess:
                    self.text_parts.popleft()
                    self.text_len -= len(head)
                    excess -= len(head)
                else:
                    self.text_parts[0] = head[excess:]
                    self.text_len -= excess
                    excess = 0

    def render_text(self) -> str:
        if not self.text_parts and not self.text_truncated:
            return ""
        text = "".join(self.text_parts)
        return (_TRUNCATED_PREFIX + text) if self.text_truncated else text

    def turn_to(self, writer: str, max_chars: int = MAX_SUBAGENT_TEXT_CHARS) -> None:
        """The next text is from session ``writer``: on a new line if it is another one."""
        if self.writer not in (None, writer):
            self.in_thought = False
            self.thought_line_open = False
            if not self._ends_with_newline():
                self._append_text("\n", max_chars)
        self.writer = writer

    def _ends_with_newline(self) -> bool:
        return not self.text_parts or self.text_parts[-1].endswith("\n")

    def append_message(
        self, text: str, writer: str, max_chars: int = MAX_SUBAGENT_TEXT_CHARS
    ) -> str:
        if not text:
            return ""
        self.turn_to(writer, max_chars)
        parts: list[str] = []
        if self.in_thought:
            self.in_thought = False
            self.thought_line_open = False
            if not self._ends_with_newline():
                parts.append("\n")
        parts.append(text)
        delta = "".join(parts)
        self._append_text(delta, max_chars)
        return delta

    def append_thought(
        self, text: str, writer: str, max_chars: int = MAX_SUBAGENT_TEXT_CHARS
    ) -> str:
        if not text:
            return ""
        self.turn_to(writer, max_chars)
        parts: list[str] = []
        ends_nl = self._ends_with_newline()
        for segment in text.splitlines(keepends=True):
            if not self.thought_line_open:
                if not ends_nl:
                    parts.append("\n")
                    ends_nl = True
                if segment == "\n":
                    parts.append("\n")
                    continue
                parts.append("💭 ")
                self.thought_line_open = True
            parts.append(segment)
            if segment.endswith("\n"):
                self.thought_line_open = False
                ends_nl = True
            else:
                ends_nl = False
        self.in_thought = True
        delta = "".join(parts)
        self._append_text(delta, max_chars)
        return delta

    def append_line(self, line: str, writer: str, max_chars: int = MAX_SUBAGENT_TEXT_CHARS) -> str:
        if not line:
            return ""
        self.turn_to(writer, max_chars)
        self.in_thought = False
        self.thought_line_open = False
        prefix = "" if self._ends_with_newline() else "\n"
        delta = f"{prefix}{line}\n"
        self._append_text(delta, max_chars)
        return delta


@dataclass(slots=True)
class _SessionState:
    mode_config_id: str | None = None
    last_mode_id: str | None = None
    pending_prompts: deque[_HeldPrompt] = field(default_factory=deque)
    tool_calls: dict[str, _ToolCallState] = field(default_factory=dict)
    terminals: dict[str, _TerminalState] = field(default_factory=dict)
    terminal_tool_calls: dict[str, set[str]] = field(default_factory=dict)
    compactions: dict[str, str] = field(default_factory=dict)
    streamed_message_ids: set[str] = field(default_factory=set)
    loads: int = 0
    """``session/load`` requests in flight: their replay has the client's own prompts too."""
    own_message_ids: set[str] = field(default_factory=set)
    """User messages that are this client's own prompts: it shows them itself."""
    undecided: list[JsonRecord] = field(default_factory=list)
    """User messages held back: the echo of a prompt not accepted yet, or somebody else's."""
    idles: int = 0
    """How many times the session went ``idle``."""
    last_idle: JsonRecord | None = None
    inserted_at: dict[str, int] = field(default_factory=dict)
    """``idles`` when a user message was inserted: an ``idle`` before that is not its end."""
    usage: JsonRecord = field(default_factory=dict)
    """Values of the v2 ``usage_update`` patches so far; v1 needs ``used`` and ``size`` in each."""
    token_usage_sent: bool = False
    """The client got ``token_usage`` since the last idle state: the removed ``usage`` of
    the prompt response would report the same tokens again and is left out."""

    @property
    def unanswered(self) -> list[_HeldPrompt]:
        """The client's prompts whose ``messageId`` is not known yet."""
        return [held for held in self.pending_prompts if not held.accepted]


@dataclass(slots=True)
class _History:
    """What was sent of a session and its child sessions, see ``_forget_history``."""

    session_id: str
    streamed_message_ids: set[str]
    tool_calls: dict[str, _ToolCallState]
    terminals: dict[str, _TerminalState]
    terminal_tool_calls: dict[str, set[str]]
    compactions: dict[str, str]
    children: dict[str, _ChildSessionState]
    live: list[tuple[str, JsonRecord]] | None = field(default_factory=list)
    """Updates (with their session) since then: a running turn's, as long as there was no user
    message. That is how a replay begins (``None``)."""


_CONTENT_UPDATES = (
    "tool_call_update",
    "tool_call_content_chunk",
    "terminal_update",
    "terminal_output_chunk",
    "subagent_update",
)
"""Updates of a session whose content is collected and sent as a whole each time."""


# --- Pure translation helpers --------------------------------------------------------


def _apply_usage_patch(state: JsonRecord, update: JsonRecord) -> JsonRecord | None:
    """Apply a v2 ``usage_update`` patch to ``state``; return the v1 update, if it can be sent.

    v2 sends patches (an omitted field stays, ``null`` clears it, ``_meta`` is patched
    by top-level key); a v1 update carries ``used`` and ``size`` every time. Without
    both known, nothing is sent. ``cumulativeUsage`` is a patch field in v1 too, so a
    cleared total stays in ``state`` as ``None`` and is sent as ``null``.
    """
    for key in ("used", "size", "cost"):
        if key in update:
            if update[key] is None:
                state.pop(key, None)
            else:
                state[key] = update[key]
    if "cumulativeUsage" in update:
        state["cumulativeUsage"] = update["cumulativeUsage"]
    if "_meta" in update:
        patch = update["_meta"]
        if patch is None:
            state.pop("_meta", None)
        elif isinstance(patch, dict):
            meta = dict(state.get("_meta") or {})
            for k, v in patch.items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v
            state["_meta"] = meta
    if not isinstance(state.get("used"), int) or not isinstance(state.get("size"), int):
        return None
    out: JsonRecord = {"sessionUpdate": "usage_update", **state}
    if not out.get("_meta"):
        out.pop("_meta", None)
    return out


def _marker_enabled(mapping: object, key: str) -> bool:
    if not isinstance(mapping, dict):
        return False
    val = mapping.get(key)
    return val is True or isinstance(val, dict)


def _client_supports_token_usage(params: JsonRecord) -> bool:
    """Whether a v1 ``initialize`` request advertises ``session.tokenUsage`` (``{}``)."""
    caps = params.get("clientCapabilities")
    session = caps.get("session") if isinstance(caps, dict) else None
    return isinstance(session, dict) and isinstance(session.get("tokenUsage"), dict)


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
    if isinstance(quota_cap := caps.get("quota"), dict):
        agent_caps["quota"] = quota_cap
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


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_GIT_EXTENDED_HEADER_PREFIXES = (
    "old mode ",
    "new mode ",
    "index ",
    "similarity index ",
    "dissimilarity index ",
)

_GIT_PATH_ESCAPES: dict[str, bytes] = {
    "\\": b"\\",
    '"': b'"',
    "a": b"\a",
    "b": b"\b",
    "f": b"\f",
    "n": b"\n",
    "r": b"\r",
    "t": b"\t",
    "v": b"\v",
}


@dataclass(slots=True)
class _ParsedHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: list[str]
    new_lines: list[str]


@dataclass(slots=True)
class _ParsedPatchFile:
    old_path: str | None = None
    new_path: str | None = None
    op_hint: str | None = None
    from_dev_null: bool = False
    to_dev_null: bool = False
    is_binary: bool = False
    seen_unified_headers: bool = False
    hunks: list[_ParsedHunk] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)


def _unquote_git_path(token: str) -> str:
    if not (token.startswith('"') and token.endswith('"') and len(token) >= len('""')):
        return token
    inner = token[1:-1]
    buf = bytearray()
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt in _GIT_PATH_ESCAPES:
                buf.extend(_GIT_PATH_ESCAPES[nxt])
                i += 2
                continue
            if i + 3 < n and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                buf.append(int(inner[i + 1 : i + 4], 8) & 0xFF)
                i += 4
                continue
        buf.extend(ch.encode("utf-8"))
        i += 1
    return buf.decode("utf-8", errors="replace")


def _strip_git_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _parse_diff_git_paths(rest: str) -> tuple[str | None, str | None]:
    rest = rest.strip()
    if not rest:
        return None, None
    if rest.startswith('"'):
        end = 1
        while end < len(rest):
            if rest[end] == "\\" and end + 1 < len(rest):
                end += 2
            elif rest[end] == '"':
                end += 1
                break
            else:
                end += 1
        a_tok = _unquote_git_path(rest[:end])
        b_tok = _unquote_git_path(rest[end:].strip())
        if not a_tok or not b_tok:
            return None, None
        return _strip_git_prefix(a_tok, "a/"), _strip_git_prefix(b_tok, "b/")
    if rest.startswith("a/") and " b/" in rest:
        a_part, b_part = rest.split(" b/", 1)
        return _strip_git_prefix(a_part, "a/"), _unquote_git_path(b_part.strip())
    a_raw, sep, b_raw = rest.partition(" ")
    if sep:
        a_tok = _unquote_git_path(a_raw)
        b_tok = _unquote_git_path(b_raw.strip())
        return _strip_git_prefix(a_tok, "a/"), _strip_git_prefix(b_tok, "b/")
    return None, None


def _parse_unified_header_path(raw: str, prefix: str) -> tuple[str | None, bool]:
    token = raw.split("\t", 1)[0].strip()
    if not token:
        return None, False
    unquoted = _unquote_git_path(token)
    if unquoted == "/dev/null":
        return None, True
    return _strip_git_prefix(unquoted, prefix), False


def _parse_hunk(lines: list[str], start_idx: int, current: _ParsedPatchFile) -> int | None:
    match = _HUNK_HEADER_RE.match(lines[start_idx])
    if match is None:
        return None
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    old_rem = old_count
    new_rem = new_count
    old_lines: list[str] = []
    new_lines: list[str] = []
    current.raw_lines.append(lines[start_idx])
    i = start_idx + 1
    n = len(lines)

    valid = True
    # Lines keep their newline; git's "\\ No newline at end of file" strips it from the
    # line before it (on the side(s) that line belongs to).
    last: list[list[str]] = []

    def no_newline() -> None:
        for side in last:
            if side and side[-1].endswith("\n"):
                side[-1] = side[-1][:-1]

    while (old_rem > 0 or new_rem > 0) and valid:
        if i >= n:
            valid = False
            break
        hline = lines[i]
        current.raw_lines.append(hline)
        if hline.startswith(" ") or hline == "":
            if old_rem == 0 or new_rem == 0:
                valid = False
            else:
                text_line = (hline[1:] if hline else "") + "\n"
                old_lines.append(text_line)
                new_lines.append(text_line)
                last = [old_lines, new_lines]
                old_rem -= 1
                new_rem -= 1
        elif hline.startswith("-"):
            if old_rem == 0:
                valid = False
            else:
                old_lines.append(hline[1:] + "\n")
                last = [old_lines]
                old_rem -= 1
        elif hline.startswith("+"):
            if new_rem == 0:
                valid = False
            else:
                new_lines.append(hline[1:] + "\n")
                last = [new_lines]
                new_rem -= 1
        elif hline.startswith("\\"):
            no_newline()
        else:
            valid = False
        i += 1

    if not valid:
        return None

    while i < n and lines[i].startswith("\\"):
        current.raw_lines.append(lines[i])
        no_newline()
        i += 1
    current.hunks.append(
        _ParsedHunk(
            old_start=old_start,
            old_count=old_count,
            new_start=new_start,
            new_count=new_count,
            old_lines=old_lines,
            new_lines=new_lines,
        )
    )
    return i


def _apply_git_extended_header(line: str, current: _ParsedPatchFile) -> bool:
    current.raw_lines.append(line)
    if line.startswith("new file mode "):
        current.op_hint = "add"
    elif line.startswith("deleted file mode "):
        current.op_hint = "delete"
    elif line.startswith("rename from "):
        current.op_hint = "move"
        current.old_path = _unquote_git_path(line[len("rename from ") :].strip())
    elif line.startswith("rename to "):
        current.op_hint = "move"
        current.new_path = _unquote_git_path(line[len("rename to ") :].strip())
    elif line.startswith("copy from "):
        current.op_hint = "copy"
        current.old_path = _unquote_git_path(line[len("copy from ") :].strip())
    elif line.startswith("copy to "):
        current.op_hint = "copy"
        current.new_path = _unquote_git_path(line[len("copy to ") :].strip())
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        current.is_binary = True
    elif not line.startswith(_GIT_EXTENDED_HEADER_PREFIXES):
        return False
    return True


def _parse_git_patch(text: str) -> list[_ParsedPatchFile] | None:
    lines = text.splitlines()
    if not lines:
        return None

    files: list[_ParsedPatchFile] = []
    current: _ParsedPatchFile | None = None
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        if current is None and not line:
            i += 1
            continue

        if line.startswith("diff --git "):
            old_p, new_p = _parse_diff_git_paths(line[len("diff --git ") :])
            current = _ParsedPatchFile(old_path=old_p, new_path=new_p, raw_lines=[line])
            files.append(current)
            i += 1
            continue

        if (
            line.startswith("--- ")
            and i + 1 < n
            and lines[i + 1].startswith("+++ ")
            and (current is None or not current.is_binary)
        ):
            if current is None or current.seen_unified_headers or current.hunks:
                current = _ParsedPatchFile()
                files.append(current)
            current.seen_unified_headers = True
            current.raw_lines.extend((line, lines[i + 1]))
            old_p, is_old_null = _parse_unified_header_path(line[4:], "a/")
            new_p, is_new_null = _parse_unified_header_path(lines[i + 1][4:], "b/")
            if is_old_null:
                current.from_dev_null = True
                if current.op_hint is None:
                    current.op_hint = "add"
            elif old_p is not None:
                current.old_path = old_p
            if is_new_null:
                current.to_dev_null = True
                if current.op_hint is None:
                    current.op_hint = "delete"
            elif new_p is not None:
                current.new_path = new_p
            i += 2
            continue

        if current is None:
            return None

        if current.is_binary:
            current.raw_lines.append(line)
            i += 1
            continue

        if line.startswith("@@ "):
            next_i = _parse_hunk(lines, i, current)
            if next_i is None:
                return None
            i = next_i
            continue

        if not line:
            i += 1
            continue

        if current.hunks or not _apply_git_extended_header(line, current):
            return None
        i += 1

    return files or None


def _rebuild_texts_from_hunks(hunks: list[_ParsedHunk]) -> tuple[str, str]:
    old_lines: list[str] = []
    new_lines: list[str] = []
    prev: _ParsedHunk | None = None
    for hunk in hunks:
        if prev is not None:
            prev_old_next = prev.old_start + (prev.old_count if prev.old_count > 0 else 1)
            prev_new_next = prev.new_start + (prev.new_count if prev.new_count > 0 else 1)
            if hunk.old_start > prev_old_next or hunk.new_start > prev_new_next:
                old_lines.append("...\n")
                new_lines.append("...\n")
        old_lines.extend(hunk.old_lines)
        new_lines.extend(hunk.new_lines)
        prev = hunk
    return "".join(old_lines), "".join(new_lines)


def _path_matches(candidate: str, patch_path: str) -> bool:
    c_norm = candidate.replace("\\", "/")
    p_norm = patch_path.replace("\\", "/")
    if c_norm == p_norm:
        return True
    p_stripped = p_norm.lstrip("/")
    if not p_stripped:
        return False
    return c_norm == "/" + p_stripped or c_norm.endswith("/" + p_stripped)


def _match_diff_change(
    sec: _ParsedPatchFile,
    changes: list[JsonRecord],
    used: set[int],
    section_count: int,
) -> JsonRecord | None:
    target = sec.old_path if sec.op_hint == "delete" else (sec.new_path or sec.old_path)
    if target:
        if sec.old_path and sec.new_path and sec.old_path != sec.new_path:
            for idx, change in enumerate(changes):
                if idx in used:
                    continue
                c_path = change.get("path")
                c_old = change.get("oldPath")
                if (
                    isinstance(c_path, str)
                    and isinstance(c_old, str)
                    and _path_matches(c_path, sec.new_path)
                    and _path_matches(c_old, sec.old_path)
                ):
                    used.add(idx)
                    return change
        for idx, change in enumerate(changes):
            if idx in used:
                continue
            c_path = change.get("path")
            if isinstance(c_path, str) and _path_matches(c_path, target):
                used.add(idx)
                return change
    if section_count == 1 and len(changes) == 1 and 0 not in used:
        used.add(0)
        return changes[0]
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


def _diff_text_fallback(diff: JsonRecord) -> list[JsonRecord]:
    return [
        {
            "type": "content",
            "content": {"type": "text", "text": _translate_diff_to_text(diff)},
        }
    ]


def _translate_diff_section(
    sec: _ParsedPatchFile,
    change: JsonRecord | None,
) -> list[JsonRecord] | None:
    if sec.is_binary or (change is not None and change.get("fileType") == "binary"):
        return None

    raw_op = change.get("operation") if change is not None else None
    op = (
        raw_op
        if isinstance(raw_op, str) and raw_op in ("add", "delete", "modify", "move", "copy")
        else (sec.op_hint or "modify")
    )
    c_path = change.get("path") if change is not None else None
    c_old_path = change.get("oldPath") if change is not None else None
    path = (
        c_path
        if isinstance(c_path, str) and c_path
        else (sec.old_path if op == "delete" else (sec.new_path or sec.old_path))
    )
    if not path:
        return None
    old_path = c_old_path if isinstance(c_old_path, str) and c_old_path else sec.old_path

    out: list[JsonRecord] | None = None
    old_text, new_text = _rebuild_texts_from_hunks(sec.hunks)
    if op == "add":
        out = [{"type": "diff", "path": path, "oldText": None, "newText": new_text}]
    elif op == "delete":
        out = [{"type": "diff", "path": path, "oldText": old_text, "newText": ""}]
    elif op in ("move", "copy"):
        out = []
        if old_path:
            verb = "Moved" if op == "move" else "Copied"
            out.append({
                "type": "content",
                "content": {"type": "text", "text": f"{verb} {old_path} -> {path}"},
            })
        v1_old: str | None = None if sec.from_dev_null else old_text
        out.append({"type": "diff", "path": path, "oldText": v1_old, "newText": new_text})
    elif sec.hunks:
        out = [{"type": "diff", "path": path, "oldText": old_text, "newText": new_text}]
    return out


def _translate_diff_to_v1_items(diff: JsonRecord) -> list[JsonRecord]:
    patch = diff.get("patch")
    if (
        not isinstance(patch, dict)
        or patch.get("format") != "git_patch"
        or not isinstance(patch_text := patch.get("text"), str)
        or not patch_text
        or not (sections := _parse_git_patch(patch_text))
    ):
        return _diff_text_fallback(diff)

    raw_changes = diff.get("changes")
    changes: list[JsonRecord] = (
        [c for c in raw_changes if isinstance(c, dict)] if isinstance(raw_changes, list) else []
    )
    used_changes: set[int] = set()
    section_count = len(sections)
    items: list[JsonRecord] = []

    for sec in sections:
        change = _match_diff_change(sec, changes, used_changes, section_count)
        translated = _translate_diff_section(sec, change)
        if translated is None:
            if section_count == 1:
                return _diff_text_fallback(diff)
            fallback_label = "[binary diff]" if sec.is_binary else "[diff]"
            raw_text = "\n".join(sec.raw_lines).strip() or fallback_label
            items.append({"type": "content", "content": {"type": "text", "text": raw_text}})
        else:
            items.extend(translated)

    return items or _diff_text_fallback(diff)


def _format_notice_text(update: JsonRecord) -> str | None:
    title = update.get("title")
    if not isinstance(title, str) or not title:
        return None
    description = update.get("description")
    body = f"{title}: {description}" if isinstance(description, str) and description else title
    severity = update.get("severity")
    if severity in ("warning", "error"):
        return f"⚠️ {body}\n"
    return f"{body}\n"


def _format_compaction_text(status: str, error: object) -> str:
    match status:
        case "in_progress":
            return "Compacting context...\n"
        case "completed":
            return "Context compacted.\n"
        case "failed":
            if isinstance(error, str) and error:
                return f"Context compaction failed: {error}\n"
            return "Context compaction failed.\n"
        case "cancelled":
            return "Context compaction cancelled.\n"
        case _:
            return f"Context compaction: {status}\n"


def _render_terminal(term: _TerminalState) -> str:
    parts: list[str] = []
    if term.command:
        parts.append(f"$ {term.command}")
    if term.output_bytes or term.output_truncated:
        text = term.output_bytes.decode("utf-8", errors="replace")
        if term.output_truncated:
            text = _TRUNCATED_PREFIX + text
        parts.append(text)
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


def _is_cancelled_error(error: object) -> bool:
    return isinstance(error, dict) and error.get("code") == REQUEST_CANCELLED


def _cancelled_prompt_answer(client_id: Any) -> bytes:
    return encode_frame({"jsonrpc": "2.0", "id": client_id, "result": {"stopReason": "cancelled"}})


def _content_key(blocks: list[Any]) -> tuple[str, list[Any]]:
    """What identifies the content of a user message: its text, and its other blocks."""
    texts: list[str] = []
    others: list[Any] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text")))
        elif isinstance(block, dict):
            resource = block.get("resource")
            uri = resource.get("uri") if isinstance(resource, dict) else block.get("uri")
            others.append((block.get("type"), uri or block.get("data")))
        else:
            others.append(block)
    return "".join(texts).strip(), others


def _looks_like(updates: list[JsonRecord], prompt: Any) -> bool:
    """Whether a user message (its updates so far) may be the echo of ``prompt``."""
    content: list[Any] = []
    for update in updates:
        value = update.get("content")
        if update.get("sessionUpdate") == "user_message_chunk":
            content.append(value)
        elif isinstance(value, list):
            content = list(value)
    if not content or not isinstance(prompt, list):
        return False
    text, others = _content_key(content)
    prompt_text, prompt_others = _content_key(prompt)
    if (text, others) == (prompt_text, prompt_others):
        return True
    streaming = updates[-1].get("sessionUpdate") == "user_message_chunk"
    return streaming and prompt_text.startswith(text) and prompt_others[: len(others)] == others


class _V1AdapterBridge:
    """Shared protocol state and bidirectional translator for a v2 agent serving v1 clients."""

    def __init__(
        self,
        *,
        snapshot_interval: float = 0.0,
        max_terminal_output_bytes: int = MAX_TERMINAL_OUTPUT_BYTES,
        max_subagent_text_chars: int = MAX_SUBAGENT_TEXT_CHARS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mode: CompatMode = "pending"
        self.client_supports_prompt_suggestions = False
        self.client_supports_token_usage = False
        self.in_flight: dict[IdKey, _InFlightRequest] = {}
        self.sessions: dict[str, _SessionState] = {}
        self.child_sessions: dict[str, _ChildSessionState] = {}
        self._perm_seq = 0
        self.write_lock = asyncio.Lock()
        self.snapshot_interval = snapshot_interval
        self.max_terminal_output_bytes = max_terminal_output_bytes
        self.max_subagent_text_chars = max_subagent_text_chars
        self._clock = clock
        self._throttled: dict[int, tuple[str, _ToolCallState]] = {}
        """Tool calls with a snapshot held back, by ``id()``, each with its session."""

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

    def _visible_session(self, session_id: str) -> str | None:
        """The session the client knows that ``session_id`` is (or is somewhere below).

        ``None`` if the parents go round in a circle.
        """
        seen: set[str] = set()
        while (child := self.child_sessions.get(session_id)) is not None:
            if session_id in seen:
                return None
            seen.add(session_id)
            session_id = child.parent_session_id
        return session_id

    def _children_below(self, session_id: str) -> list[_ChildSessionState]:
        """All child sessions of a session the client knows, nested ones included."""
        children = self.child_sessions.items()
        return [child for key, child in children if self._visible_session(key) == session_id]

    def _forget_history(self, session_id: str) -> _History:
        """What was sent of a session does not count anymore: a replay has it all again.

        Returns what was forgotten, for ``_restore_history``.
        """
        session = self._get_session(session_id)
        children = self._children_below(session_id)
        history = _History(
            session_id=session_id,
            streamed_message_ids=session.streamed_message_ids,
            tool_calls=session.tool_calls,
            terminals=session.terminals,
            terminal_tool_calls=session.terminal_tool_calls,
            compactions=session.compactions,
            children={child.child_session_id: child for child in children},
        )
        session.streamed_message_ids = set()
        session.tool_calls = {}
        session.terminals = {}
        session.terminal_tool_calls = {}
        session.compactions = {}
        for child in children:
            # Still a child: it may send something before the replay announces it again
            self.child_sessions[child.child_session_id] = _ChildSessionState(
                child_session_id=child.child_session_id,
                parent_session_id=child.parent_session_id,
                parent_tool_call_id=child.parent_tool_call_id,
                title=child.title,
            )
        return history

    def _note_during_load(self, session_id: str, update: JsonRecord) -> None:
        """Keep an update that comes before the agent has answered a ``session/load``."""
        visible = self._visible_session(session_id)
        kind = update.get("sessionUpdate")
        for req in self.in_flight.values():
            if not isinstance(req, _InFlightSessionSetup) or (history := req.history) is None:
                continue
            if history.session_id != visible or history.live is None:
                continue
            if kind in _CONTENT_UPDATES or (session_id != visible and kind != "token_usage"):
                history.live.append((session_id, update))
            elif kind in ("user_message", "user_message_chunk"):
                history.live = None

    def _restore_history(self, history: _History) -> list[bytes]:
        """The agent refused the load: no replay comes, and a running turn goes on.

        Returns what the turn sent in the meantime, as it is with the content before the load.
        """
        session = self._get_session(history.session_id)
        session.streamed_message_ids |= history.streamed_message_ids
        if history.live:
            for child in self._children_below(history.session_id):
                del self.child_sessions[child.child_session_id]
            self.child_sessions |= history.children
            session.tool_calls = history.tool_calls
            session.terminals = history.terminals
            session.terminal_tool_calls = history.terminal_tool_calls
            session.compactions |= history.compactions
            frames: list[bytes] = []
            for session_id, update in history.live:
                translated = self._translate_session_update(session_id, update)
                child = self.child_sessions.get(session_id)
                # Text without a tool call was sent as a message already
                if child is None or self._text_owner(child).parent_tool_call_id is not None:
                    frames += translated
            frames.extend(self._flush_session_snapshots(history.session_id, session))
            return frames
        session.tool_calls |= history.tool_calls
        session.terminals |= history.terminals
        session.terminal_tool_calls |= history.terminal_tool_calls
        session.compactions |= history.compactions
        self.child_sessions |= history.children
        return self._flush_session_snapshots(history.session_id, session)

    def _text_owner(self, child: _ChildSessionState) -> _ChildSessionState:
        """The session that collects the text of ``child``.

        Itself, unless only a session above it has a tool call that the client sees.
        """
        owner: _ChildSessionState | None = child
        seen: set[str] = set()
        while owner is not None and owner.child_session_id not in seen:
            if owner.parent_tool_call_id is not None:
                return owner
            seen.add(owner.child_session_id)
            owner = self.child_sessions.get(owner.parent_session_id)
        return child

    def _unlink_tool_call_refs(self, session: _SessionState, tc: _ToolCallState) -> None:
        for item in tc.items:
            if isinstance(item, _TerminalRefItem):
                refs = session.terminal_tool_calls.get(item.terminal_id)
                if refs is not None:
                    refs.discard(tc.tool_call_id)

    def _convert_tool_call_content_items(
        self,
        session_id: str,
        session: _SessionState,
        tool_call_id: str,
        raw_item: object,
    ) -> list[_StoredContentItem]:
        if not isinstance(raw_item, dict):
            return []
        item_type = raw_item.get("type")
        if item_type == "content":
            if (block := _translate_content_block_to_v1(raw_item.get("content"))) is not None:
                out: JsonRecord = {"type": "content", "content": block}
                if isinstance(meta := raw_item.get("_meta"), dict):
                    out["_meta"] = meta
                return [_StaticContentItem(out)]
        elif item_type == "diff":
            return [
                _StaticContentItem(v1_item) for v1_item in _translate_diff_to_v1_items(raw_item)
            ]
        elif item_type == "terminal" and isinstance(tid := raw_item.get("terminalId"), str):
            session.terminal_tool_calls.setdefault(tid, set()).add(tool_call_id)
            return [_TerminalRefItem(tid)]
        elif item_type == "session" and isinstance(child_id := raw_item.get("sessionId"), str):
            child = self._get_child(child_id, session_id)
            child.parent_tool_call_id = tool_call_id
            return [_SubagentRefItem(child_id)]
        return []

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
                if child is not None and (text := child.render_text()):
                    rendered.append({
                        "type": "content",
                        "content": {"type": "text", "text": text},
                    })
        return rendered

    def _maybe_emit_tool_call_snapshot(
        self,
        session_id: str,
        session: _SessionState,
        tc: _ToolCallState,
        *,
        force: bool,
    ) -> bytes | None:
        now = self._clock()
        if (
            not force
            and self.snapshot_interval > 0
            and tc.last_snapshot_at is not None
            and (now - tc.last_snapshot_at) < self.snapshot_interval
        ):
            tc.snapshot_dirty = True
            self._throttled[id(tc)] = session_id, tc
            return None
        tc.snapshot_dirty = False
        tc.last_snapshot_at = now
        return self._encode_session_update(
            session_id,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tc.tool_call_id,
                "content": self._render_tool_call_items(session, tc.items),
            },
        )

    def _flush_session_snapshots(
        self,
        session_id: str,
        session: _SessionState,
    ) -> list[bytes]:
        frames: list[bytes] = []
        for tc in session.tool_calls.values():
            if tc.started and tc.snapshot_dirty:
                frame = self._maybe_emit_tool_call_snapshot(session_id, session, tc, force=True)
                if frame is not None:
                    frames.append(frame)
        return frames

    def has_dirty_snapshots(self) -> bool:
        # Called for every message: must not go through all tool calls there have been
        self._throttled = {
            key: (session_id, tc)
            for key, (session_id, tc) in self._throttled.items()
            if tc.snapshot_dirty
            and (session := self.sessions.get(session_id)) is not None
            and session.tool_calls.get(tc.tool_call_id) is tc
        }
        return bool(self._throttled)

    def flush_dirty_snapshots(self) -> list[bytes]:
        if not self.has_dirty_snapshots():
            return []
        frames: list[bytes] = []
        for session_id, tc in list(self._throttled.values()):
            session = self.sessions[session_id]
            frame = self._maybe_emit_tool_call_snapshot(session_id, session, tc, force=True)
            if frame is not None:
                frames.append(frame)
        self._throttled.clear()
        return frames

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
        # Keep string versions >= 2 (e.g. "2") untouched so v2 rejects them as -32602,
        # and integer versions < 1 (e.g. 0) untouched so v2 rejects them as -32022
        # instead of selecting v1 above the requested version (ACP-INIT-205).
        if is_protocol_version(raw_version) and (
            raw_version >= V2_PROTOCOL_VERSION or raw_version < V1_PROTOCOL_VERSION
        ):
            self.in_flight[key] = _InFlightInitialize(is_v1=False)
            return [raw_frame]
        coerced = coerce_protocol_version(raw_version)
        if not is_protocol_version(coerced) or coerced >= V2_PROTOCOL_VERSION:
            return [raw_frame]
        v2_params, supports_ps = _translate_initialize_request_to_v2(raw_params)
        self.client_supports_prompt_suggestions = supports_ps
        self.client_supports_token_usage = _client_supports_token_usage(raw_params)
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
                    history=self._forget_history(sid) if isinstance(sid, str) else None,
                )
                if isinstance(sid, str):
                    self._get_session(sid).loads += 1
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
        if mode_config_id is None and session is None:
            mode_config_id = next(
                (s.mode_config_id for s in self.sessions.values() if s.mode_config_id is not None),
                None,
            )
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
        held = _HeldPrompt(client_id=msg["id"], session_id=session_id, prompt=params.get("prompt"))
        session.pending_prompts.append(held)
        self.in_flight[key] = _InFlightPrompt(session_id=session_id, held=held)
        return [raw_frame]

    def _handle_incoming_v1_notification(
        self,
        msg: JsonRecord,
        raw_frame: bytes,
        method: str,
    ) -> list[bytes]:
        if method == "$/cancel_request":
            return self._handle_incoming_cancel_request(msg, raw_frame)
        if method in _V2_CLIENT_NOTIFICATIONS or method.startswith("_"):
            return [raw_frame]
        return []

    def _handle_incoming_cancel_request(self, msg: JsonRecord, raw_frame: bytes) -> list[bytes]:
        params = msg.get("params")
        key = id_key(params.get("requestId")) if isinstance(params, dict) else None
        for session_id, session in self.sessions.items():
            prompts = session.pending_prompts
            held = next((p for p in prompts if id_key(p.client_id) == key), None)
            if key is None or held is None:
                continue
            held.cancelled = True
            # Not accepted yet: the agent still has the request. No session/cancel for it, as
            # what runs in the session can be the turn of another client.
            frames = [] if held.accepted else [raw_frame]
            if all(p.cancelled for p in prompts) and any(p.accepted for p in prompts):
                cancel = {"method": "session/cancel", "params": {"sessionId": session_id}}
                frames.append(encode_frame({"jsonrpc": "2.0", **cancel}))
            return frames
        return [raw_frame]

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
        if (
            isinstance(req, _InFlightSessionSetup)
            and req.method == "session/load"
            and req.session_id is not None
        ):
            session = self._get_session(req.session_id)
            session.loads = max(0, session.loads - 1)
            if not has_error:
                session.undecided.clear()  # The replay had them
            elif req.history is not None:
                out = [*self._restore_history(req.history), raw_frame]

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
                messages = self._settle_user_messages(session_id, held, msg.get("result"))
                if has_error:
                    session = self.sessions.get(session_id)
                    if session is not None:
                        with contextlib.suppress(ValueError):
                            session.pending_prompts.remove(held)
                    if held.answered:
                        out = []
                    else:
                        held.answered = True
                        if _is_cancelled_error(msg["error"]):
                            # Not inserted because of session/cancel (or close): v1 wants
                            # the `cancelled` stop reason for a prompt ended by a cancel.
                            out = [_cancelled_prompt_answer(held.client_id)]
                elif held.early_idle is not None and not held.answered:
                    # The prompt's work already ended before the ack (allowed by v2).
                    session = self.sessions.get(session_id)
                    if session is not None:
                        with contextlib.suppress(ValueError):
                            session.pending_prompts.remove(held)
                    held.accepted = held.answered = True
                    out = [self._prompt_answer(held, held.early_idle)]
                else:
                    # v2 prompt ack ({messageId}) is suppressed; v1 prompt answers on idle.
                    held.accepted = True
                    out = []
                out = [*messages, *out]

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
                    frames.append(_cancelled_prompt_answer(pending.client_id))
        for child in self._children_below(session_id):
            del self.child_sessions[child.child_session_id]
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

        frames: list[bytes] = []
        if session_id and (session := self.sessions.get(session_id)) is not None:
            frames.extend(self._flush_session_snapshots(session_id, session))
        frames.append(encode_frame({"jsonrpc": "2.0", "id": msg["id"], "result": v1_result}))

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
                self._note_during_load(session_id, update)
                frames = self._translate_session_update(session_id, update)
                if frames and update.get("sessionUpdate") not in _NO_OUTPUT:
                    frames = [*self._release_user_messages(session_id), *frames]
                return frames
            return []
        # elicitation/complete, auth/status_update, mcp/message, $/cancel_request, _ext pass through
        return [raw_frame]

    def _translate_session_update(self, session_id: str, update: JsonRecord) -> list[bytes]:
        # Child-session updates are folded into the parent tool call or dropped.
        kind = update.get("sessionUpdate")
        if (child := self.child_sessions.get(session_id)) is not None:
            if kind == "subagent_update":
                return self._translate_subagent_update(session_id, update)
            return self._translate_child_session_update(child, update)

        session = self._get_session(session_id)
        frames: list[bytes] = []

        match kind:
            case "user_message_chunk" | "user_message":
                frames = self._translate_user_message(session_id, session, update)
            case "agent_message_chunk" | "agent_thought_chunk":
                frames = self._translate_chunk_update(session_id, session, update)
            case "agent_message" | "agent_thought":
                frames = self._translate_message_upsert(session_id, session, update)
            case "state_update":
                frames = self._translate_state_update(session_id, session, update)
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
                if (v1_usage := _apply_usage_patch(session.usage, update)) is not None:
                    frames = [self._encode_session_update(session_id, v1_usage)]
            case "session_info_update":
                # A cleared field (`null`) is a patch in v1 too
                patches = ("title", "updatedAt")
                v1_info = {k: v for k, v in update.items() if v is not None or k in patches}
                frames = [self._encode_session_update(session_id, v1_info)]
            case "notice":
                frames = self._translate_notice_update(session_id, update)
            case "compaction_update":
                frames = self._translate_compaction_update(session_id, session, update)
            case "prompt_suggestions_update" if self.client_supports_prompt_suggestions:
                frames = [self._encode_session_update(session_id, update)]
            case "token_usage" if self.client_supports_token_usage:
                # Same shape in both versions; v1 agents must not send it unasked.
                session.token_usage_sent = True
                frames = [self._encode_session_update(session_id, update)]
            case "replay_complete":
                frames = self._flush_session_snapshots(session_id, session)
            case _:
                # replay_complete, plan_removed, session_message, session_message_chunk,
                # cursor_update, session_rewound, compaction_summary_chunk, unadvertised
                # prompt_suggestions_update and token_usage, and unknown updates are dropped.
                pass

        return frames

    def _translate_user_message(
        self, session_id: str, session: _SessionState, update: JsonRecord
    ) -> list[bytes]:
        """A user message: not sent if it is the client's own prompt (see the module docs)."""
        mid = update.get("messageId")
        if session.loads == 0:
            if isinstance(mid, str):
                session.inserted_at.setdefault(mid, session.idles)
            if mid in session.own_message_ids:
                return []
            if session.unanswered and mid not in session.streamed_message_ids:
                session.undecided.append(update)
                return []
        if update.get("sessionUpdate") == "user_message_chunk":
            return self._translate_chunk_update(session_id, session, update)
        return self._translate_message_upsert(session_id, session, update)

    def _release_user_messages(self, session_id: str) -> list[bytes]:
        """Send the user messages held back, except what looks like the client's own prompt."""
        if (visible := self._visible_session(session_id)) is None:
            return []
        session_id = visible
        session = self.sessions.get(session_id)
        if session is None or not session.undecided or session.loads:
            return []
        messages: dict[Any, list[JsonRecord]] = {}
        for update in session.undecided:
            messages.setdefault(update.get("messageId"), []).append(update)
        kept = {
            mid
            for mid, updates in messages.items()
            if any(_looks_like(updates, held.prompt) for held in session.unanswered)
        }
        session.undecided = [u for u in session.undecided if u.get("messageId") in kept]
        frames: list[bytes] = []
        for mid, updates in messages.items():
            if mid in kept:
                continue
            for update in updates:
                if update.get("sessionUpdate") == "user_message_chunk":
                    frames += self._translate_chunk_update(session_id, session, update)
                else:
                    frames += self._translate_message_upsert(session_id, session, update)
        return frames

    def _settle_user_messages(self, session_id: str, held: _HeldPrompt, result: Any) -> list[bytes]:
        """The agent answered ``held``: its ``messageId`` tells which message is its echo."""
        if (session := self.sessions.get(session_id)) is None:
            return []
        held.accepted = True
        mid = result.get("messageId") if isinstance(result, dict) else None
        if isinstance(mid, str):
            session.own_message_ids.add(mid)
            session.undecided = [u for u in session.undecided if u.get("messageId") != mid]
            if (inserted_at := session.inserted_at.get(mid)) is not None:
                # An idle after the message ended its work, one before it another turn
                held.early_idle = session.last_idle if inserted_at < session.idles else None
        return [] if session.unanswered else self._release_user_messages(session_id)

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
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        state = update.get("state")
        if state in ("running", "requires_action"):
            for held in session.pending_prompts:
                if not held.accepted:
                    held.work_seen = True
                    held.early_idle = None
            return []
        if state == "idle" and session.token_usage_sent:
            # An agent in transition sends both; the client must not count them twice.
            session.token_usage_sent = False
            update = {k: v for k, v in update.items() if k != "usage"}
        frames: list[bytes] = []
        if state == "idle":
            session.idles += 1
            session.last_idle = update
            frames.extend(self._flush_session_snapshots(session_id, session))
        if state != "idle" or not session.pending_prompts:
            return frames
        # `idle` means no foreground work is left: every prompt the agent accepted
        # before it is done, whether it got a turn of its own (queued) or was folded
        # into the running one (steered). Prompts not accepted yet stay held; if work
        # started after one was forwarded, this idle may be its own (answered on the ack).
        for held in session.pending_prompts:
            if not held.accepted and held.work_seen:
                held.early_idle = update
        done = [held for held in session.pending_prompts if held.accepted]
        session.pending_prompts = deque(h for h in session.pending_prompts if not h.accepted)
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
                    for stored in self._convert_tool_call_content_items(
                        session_id, session, tool_call_id, raw_item
                    ):
                        new_items.append(stored)
                        if isinstance(stored, _SubagentRefItem):
                            child = self.child_sessions.get(stored.child_session_id)
                            if child is not None and child.title and linked_child_title is None:
                                linked_child_title = child.title
                tc.items = new_items
                rendered = self._render_tool_call_items(session, tc.items)
                tc.snapshot_dirty = False
                if rendered or not new_items:
                    v1_update["content"] = rendered
        elif tc.snapshot_dirty and (
            update.get("status") in ("completed", "failed", "cancelled") or "rawOutput" in update
        ):
            tc.snapshot_dirty = False
            tc.last_snapshot_at = self._clock()
            v1_update["content"] = self._render_tool_call_items(session, tc.items)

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
        stored_items = self._convert_tool_call_content_items(
            session_id, session, tool_call_id, update.get("content")
        )
        if not stored_items:
            return []
        tc.items.extend(stored_items)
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
            if (
                not rendered
                and len(stored_items) == 1
                and isinstance(sub_ref := stored_items[0], _SubagentRefItem)
            ):
                # Subagent reference with no streamed text yet; update if child has title.
                child = self.child_sessions.get(sub_ref.child_session_id)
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
        *,
        force: bool = True,
    ) -> list[bytes]:
        refs = session.terminal_tool_calls.get(terminal_id)
        if not refs:
            return []
        frames: list[bytes] = []
        for tool_call_id in sorted(refs):
            tc = session.tool_calls.get(tool_call_id)
            if tc is None or not tc.started:
                continue
            frame = self._maybe_emit_tool_call_snapshot(session_id, session, tc, force=force)
            if frame is not None:
                frames.append(frame)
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
                term.output_truncated = False
            elif isinstance(raw_out, dict) and isinstance(data := raw_out.get("data"), str):
                with contextlib.suppress(ValueError):
                    term.set_output(base64.b64decode(data), self.max_terminal_output_bytes)
        if "exitStatus" in update:
            raw_exit = update["exitStatus"]
            term.exit_status = dict(raw_exit) if isinstance(raw_exit, dict) else None
        return self._emit_terminal_tool_call_updates(session_id, session, terminal_id, force=True)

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
            term.append_output(base64.b64decode(data), self.max_terminal_output_bytes)
        except ValueError:
            return []
        return self._emit_terminal_tool_call_updates(session_id, session, terminal_id, force=False)

    def _flush_owner_snapshot(self, visible: str, owner: _ChildSessionState) -> list[bytes]:
        if owner.parent_tool_call_id is None:
            return []
        parent = self._get_session(visible)
        tc = parent.tool_calls.get(owner.parent_tool_call_id)
        if tc is not None and tc.started and tc.snapshot_dirty:
            frame = self._maybe_emit_tool_call_snapshot(visible, parent, tc, force=True)
            return [frame] if frame is not None else []
        return []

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
            if (visible := self._visible_session(child_id)) is None:
                return []
            parent = self._get_session(visible)
            tc = parent.tool_calls.get(child.parent_tool_call_id)
            if tc is not None and tc.started:
                tc.title = child.title
                v1_upd: JsonRecord = {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc.tool_call_id,
                    "title": child.title,
                }
                if child.text_parts or child.text_truncated:
                    tc.snapshot_dirty = False
                    tc.last_snapshot_at = self._clock()
                    v1_upd["content"] = self._render_tool_call_items(parent, tc.items)
                return [self._encode_session_update(visible, v1_upd)]
        if update.get("state") == "idle" and (visible := self._visible_session(child_id)):
            return self._flush_owner_snapshot(visible, self._text_owner(child))
        return []

    def _translate_child_token_usage(
        self,
        visible_session_id: str,
        update: JsonRecord,
    ) -> list[bytes]:
        """Report a child session's ``token_usage`` on the session the v1 client sees.

        The client has no session for the child, so its model calls go to the closest
        ancestor session that the client can see (Token Usage RFD).
        """
        if not self.client_supports_token_usage:
            return []
        self._get_session(visible_session_id).token_usage_sent = True
        return [self._encode_session_update(visible_session_id, update)]

    def _translate_child_session_update(
        self,
        child: _ChildSessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        kind = update.get("sessionUpdate")
        writer = child.child_session_id
        if (visible := self._visible_session(writer)) is None:
            return []
        if kind == "token_usage":
            return self._translate_child_token_usage(visible, update)
        owner = self._text_owner(child)
        if kind == "state_update":
            return (
                self._flush_owner_snapshot(visible, owner) if update.get("state") == "idle" else []
            )
        max_chars = self.max_subagent_text_chars
        delta = ""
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
                delta = owner.append_message(text, writer, max_chars)
        elif kind == "agent_message":
            mid = update.get("messageId")
            if not (isinstance(mid, str) and mid in child.streamed_message_ids):
                raw_content = update.get("content")
                if isinstance(raw_content, list):
                    delta = "".join(
                        owner.append_message(text, writer, max_chars)
                        for block in raw_content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(text := block.get("text"), str)
                        and text
                    )
                    if delta and isinstance(mid, str):
                        child.streamed_message_ids.add(mid)
        elif kind == "agent_thought_chunk":
            content = update.get("content")
            if (
                isinstance(content, dict)
                and content.get("type") == "text"
                and isinstance(text := content.get("text"), str)
                and text
            ):
                if isinstance(mid := update.get("messageId"), str):
                    child.streamed_message_ids.add(mid)
                delta = owner.append_thought(text, writer, max_chars)
        elif kind == "agent_thought":
            mid = update.get("messageId")
            if not (isinstance(mid, str) and mid in child.streamed_message_ids):
                raw_content = update.get("content")
                if isinstance(raw_content, list):
                    delta = "".join(
                        owner.append_thought(text, writer, max_chars)
                        for block in raw_content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(text := block.get("text"), str)
                        and text
                    )
                    if delta and isinstance(mid, str):
                        child.streamed_message_ids.add(mid)
        elif kind == "tool_call_update":
            tc_id = update.get("toolCallId")
            if isinstance(tc_id, str) and tc_id:
                raw_title = update.get("title")
                raw_name = update.get("name")
                status = update.get("status")
                end_icon = _CHILD_TOOL_END_PREFIXES.get(status) if isinstance(status, str) else None
                tc_state = child.tool_calls.get(tc_id)
                if tc_state is None:
                    title = (
                        raw_title
                        if isinstance(raw_title, str) and raw_title
                        else raw_name
                        if isinstance(raw_name, str) and raw_name
                        else tc_id
                    )
                    tc_state = _ChildToolCallState(title=title)
                    child.tool_calls[tc_id] = tc_state
                    if end_icon is not None:
                        tc_state.ended = True
                        delta = owner.append_line(f"{end_icon} {tc_state.title}", writer, max_chars)
                    else:
                        delta = owner.append_line(f"🔧 {tc_state.title}", writer, max_chars)
                else:
                    if isinstance(raw_title, str) and raw_title:
                        tc_state.title = raw_title
                    if end_icon is not None and not tc_state.ended:
                        tc_state.ended = True
                        delta = owner.append_line(f"{end_icon} {tc_state.title}", writer, max_chars)

        if not delta:
            return []
        if owner.parent_tool_call_id is None:
            return [
                self._encode_session_update(
                    visible,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": delta},
                    },
                )
            ]
        parent = self._get_session(visible)
        tc = parent.tool_calls.get(owner.parent_tool_call_id)
        frame = (
            self._maybe_emit_tool_call_snapshot(visible, parent, tc, force=False)
            if tc is not None and tc.started
            else None
        )
        return [frame] if frame is not None else []

    def _translate_notice_update(self, session_id: str, update: JsonRecord) -> list[bytes]:
        text = _format_notice_text(update)
        if text is None:
            return []
        v1_upd: JsonRecord = {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": text},
        }
        if isinstance(meta := update.get("_meta"), dict):
            v1_upd["_meta"] = meta
        return [self._encode_session_update(session_id, v1_upd)]

    def _translate_compaction_update(
        self,
        session_id: str,
        session: _SessionState,
        update: JsonRecord,
    ) -> list[bytes]:
        compaction_id = update.get("compactionId")
        if not isinstance(compaction_id, str) or not compaction_id:
            return []
        prev_status = session.compactions.get(compaction_id)
        if "status" not in update:
            if prev_status is not None:
                return []
            new_status = "in_progress"
        else:
            raw_status = update["status"]
            if raw_status is None:
                new_status = "in_progress"
            elif isinstance(raw_status, str):
                new_status = raw_status
            else:
                return []
        if new_status == prev_status:
            return []
        session.compactions[compaction_id] = new_status
        text = _format_compaction_text(new_status, update.get("error"))
        v1_upd: JsonRecord = {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": text},
        }
        if isinstance(meta := update.get("_meta"), dict):
            v1_upd["_meta"] = meta
        return [self._encode_session_update(session_id, v1_upd)]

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
        params = msg.get("params")
        if not isinstance(params, dict):
            return [raw_frame]
        messages: list[bytes] = []
        if isinstance(session_id := params.get("sessionId"), str):
            messages = self._release_user_messages(session_id)
        if msg.get("method") == "session/request_permission":
            return [*messages, self._translate_permission_request(msg, params)]
        # mcp/message, elicitation/create, _ext pass through
        return [*messages, raw_frame]

    def _translate_permission_request(self, msg: JsonRecord, params: JsonRecord) -> bytes:
        raw_sid = params.get("sessionId")
        session_id = raw_sid if isinstance(raw_sid, str) else ""
        session_id = self._visible_session(session_id) or session_id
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
                items: list[_StoredContentItem] = []
                for raw_item in raw_content:
                    items.extend(
                        self._convert_tool_call_content_items(session_id, session, tc_id, raw_item)
                    )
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
        self._flush_task: asyncio.Task[None] | None = None
        """Waits for the end of the interval; may be cancelled."""
        self._flushing: set[asyncio.Task[None]] = set()
        """Are writing snapshots that count as sent: must not be cancelled."""
        self._closed = False

    def _sync_flush_timer(self) -> None:
        if self._closed or self._bridge.snapshot_interval <= 0 or self._bridge.mode == "v2":
            return
        if self._bridge.has_dirty_snapshots():
            if self._flush_task is None:
                self._flush_task = asyncio.create_task(self._flush_after_interval())
        elif self._flush_task is not None:
            self._flush_task.cancel()
            self._flush_task = None

    async def _flush_after_interval(self) -> None:
        await asyncio.sleep(self._bridge.snapshot_interval)
        task = self._flush_task
        self._flush_task = None
        assert task is not None
        self._flushing.add(task)
        try:
            await self._flush()
        finally:
            self._flushing.discard(task)
        self._sync_flush_timer()

    async def _flush(self) -> None:
        # Rendered before the lock is there, like all messages: they are sent in this order
        if frames := self._bridge.flush_dirty_snapshots():
            with contextlib.suppress(anyio.ClosedResourceError, anyio.BrokenResourceError):
                async with self._bridge.write_lock:
                    for out_frame in frames:
                        await self._inner.send(out_frame)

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
        if outgoing:
            async with self._bridge.write_lock:
                for out_frame in outgoing:
                    await self._inner.send(out_frame)
        self._sync_flush_timer()

    async def aclose(self) -> None:
        if self._flush_task is not None:
            self._flush_task.cancel()
            self._flush_task = None
        try:
            if not self._closed and self._bridge.mode != "v2":
                self._closed = True
                # The last output of an agent that ends; a client that doesn't read
                # must not hold up the end.
                with anyio.move_on_after(CLOSE_FLUSH_SECONDS):
                    if self._flushing:
                        await asyncio.wait(self._flushing)
                    await self._flush()
        finally:
            self._closed = True
            for task in self._flushing:
                task.cancel()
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
    bridge = _V1AdapterBridge(snapshot_interval=SNAPSHOT_INTERVAL_SECONDS)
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
