"""Shared v2 types: identifiers, errors, implementation info, usage and annotations."""

from collections.abc import Sequence  # noqa: TC003
from typing import Annotated, Any, Literal

from pydantic import MISSING, Field, StrictInt, StrictStr, StringConstraints

from aclientp.schema.lenient import OPEN_UNION, DefaultOnError, SkipInvalidItems
from aclientp.schema.v2.base import AnnotatedObject, Schema


# --- Identifiers ------------------------------------------------------------------

SessionId = str
"""Unique identifier of a session."""

MessageId = str
"""Unique identifier of a message within a session."""

ToolCallId = str
"""Unique identifier of a tool call within a session."""

TerminalId = str
"""Unique identifier of a display terminal within a session."""

PlanId = str
"""Unique identifier of a plan within a session."""

CompactionId = str
"""Unique identifier of a context compaction within a session."""

CursorId = str
"""**UNSTABLE**: Agent-owned identifier of a session cursor, unique within its session."""

PermissionOptionId = str
"""Unique identifier of a permission option."""

ElicitationId = str
"""Unique identifier of an elicitation."""

AuthMethodId = str
"""Unique identifier of an authentication method."""

QuotaPoolId = str
"""**UNSTABLE**: Identifies a quota pool, unique within a snapshot."""

QuotaMeterId = str
"""**UNSTABLE**: Identifies a quota meter, unique within its pool."""

ProviderId = str
"""**UNSTABLE**: Unique identifier of an LLM provider."""

SessionConfigId = str
"""Unique identifier of a session config option."""

SessionConfigValueId = str
"""Unique identifier of a value of a select config option."""

SessionConfigGroupId = str
"""Unique identifier of a group of select config option values."""

SessionListCursor = str
"""Opaque pagination cursor of ``session/list``."""

McpServerAcpId = str
"""**UNSTABLE**: Identifier of an MCP server provided over ACP."""

McpRequestId = str
"""**UNSTABLE**: Identifier of an MCP request carried over ACP."""

IDEMPOTENCY_KEY_MAX_LENGTH = 255
"""Longest ``idempotencyKey``, in characters (code points, like JSON Schema ``maxLength``)."""

IdempotencyKey = Annotated[
    str, StringConstraints(min_length=1, max_length=IDEMPOTENCY_KEY_MAX_LENGTH)
]
"""Client-chosen key that makes a ``session/prompt`` retry insert at most one message.

An opaque, case-sensitive string of 1 to 255 characters, scoped to the session. Any other
value fails validation, so the request is answered with ``-32602`` (never treated as
omitted). See :mod:`aclientp.v2.idempotency`."""

MediaType = str
"""A MIME type, e.g. ``image/png``."""

AbsolutePath = str
"""An absolute filesystem path."""

ProtocolVersion = int
"""An ACP protocol version number."""

RequestId = StrictInt | StrictStr
"""A JSON-RPC request ID. Unlike base JSON-RPC, it MUST NOT be ``null``.

Strict: ``true`` is no ID (lax mode would read it as ``1``), nor is ``1.0``.
"""


# --- Errors -----------------------------------------------------------------------

ErrorCode = int
"""A JSON-RPC error code: one of :data:`ERROR_CODES` or another integer."""

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
REQUEST_CANCELLED = -32800
AUTH_REQUIRED = -32000
RESOURCE_NOT_FOUND = -32002
UNSUPPORTED_PROTOCOL_VERSION = -32022
QUOTA_EXCEEDED = -32003
"""**UNSTABLE**: A quota limit was reached; the data is a :class:`QuotaExceededErrorData`."""
OVERLOADED = -32004
"""**UNSTABLE**: The receiver, or a service it depends on, is at capacity; a later attempt
can succeed."""

ERROR_CODES: dict[int, str] = {
    PARSE_ERROR: "Parse error",
    INVALID_REQUEST: "Invalid request",
    METHOD_NOT_FOUND: "Method not found",
    INVALID_PARAMS: "Invalid params",
    INTERNAL_ERROR: "Internal error",
    REQUEST_CANCELLED: "Request cancelled",
    AUTH_REQUIRED: "Authentication required",
    RESOURCE_NOT_FOUND: "Resource not found",
    UNSUPPORTED_PROTOCOL_VERSION: "Unsupported protocol version",
    QUOTA_EXCEEDED: "Quota exceeded",
    OVERLOADED: "Overloaded",
}
"""Error codes the protocol defines, with their standard messages."""


class UnsupportedProtocolVersionErrorData(AnnotatedObject):
    """Data of the ``-32022`` (Unsupported protocol version) error."""

    requested: ProtocolVersion
    """The protocol version the Client requested."""

    supported: Sequence[ProtocolVersion]
    """The protocol versions the Agent supports."""


class SessionNotFoundErrorData(AnnotatedObject):
    """Data of the ``-32002`` (Resource not found) error for an unknown or inactive session."""

    session_id: SessionId
    """The session ID from the request."""


class QuotaExceededErrorData(AnnotatedObject):
    """**UNSTABLE**: Data of the ``-32003`` (Quota exceeded) error.

    ``pool_id`` and ``meter_id`` match the snapshot from ``quota/status`` or
    ``quota/status_update``; agents that do not advertise the ``quota`` capability
    SHOULD omit them.
    """

    pool_id: DefaultOnError[QuotaPoolId | MISSING | None] = MISSING
    """The pool whose limit was reached."""

    meter_id: DefaultOnError[QuotaMeterId | MISSING | None] = MISSING
    """The meter whose limit was reached, in that pool."""

    resets_at: DefaultOnError[str | MISSING | None] = MISSING
    """RFC 3339 timestamp of when the limit resets (repeats the meter's ``resetsAt``)."""


ErrorData = Annotated[
    UnsupportedProtocolVersionErrorData | SessionNotFoundErrorData | QuotaExceededErrorData | Any,
    OPEN_UNION,
]
"""Data of an :class:`Error`: a shape ACP defines, or any other value."""


class Error(Schema):
    """A JSON-RPC error object."""

    code: ErrorCode
    """The error type, e.g. :data:`INVALID_PARAMS`."""

    message: str
    """A short, single-sentence description of the error."""

    data: DefaultOnError[ErrorData | MISSING | None] = MISSING
    """Additional information about the error."""


# --- Implementation info ----------------------------------------------------------

IconTheme = Literal["light", "dark"] | str
"""Theme an icon is designed for. Values starting with ``_`` are extensions."""


class Icon(AnnotatedObject):
    """An optionally sized icon a user interface can display."""

    src: str
    """URI of the icon. MUST be an ``https:`` or ``data:`` URI."""

    mime_type: DefaultOnError[MediaType | MISSING | None] = MISSING
    """MIME type override, if the source's type is missing or generic."""

    sizes: DefaultOnError[SkipInvalidItems[Sequence[str] | MISSING | None]] = MISSING
    """Sizes the icon can be used at, each ``WxH`` (e.g. ``48x48``) or ``any``."""

    theme: DefaultOnError[IconTheme | MISSING | None] = MISSING
    """Theme the icon is designed for; omitted means not theme-specific."""


class Implementation(AnnotatedObject):
    """Name and version of a client or agent implementation."""

    name: str
    """Programmatic name; also the display name if ``title`` is not set."""

    title: DefaultOnError[str | MISSING | None] = MISSING
    """Human-readable name for user interfaces."""

    version: str
    """Version of the implementation, e.g. ``1.0.0``."""


# --- Usage ------------------------------------------------------------------------


class Usage(AnnotatedObject):
    """**UNSTABLE**: Token counts: of model calls (``token_usage``) or of a running total.

    Only ``total_tokens`` is required (upstream #3129); an omitted or ``None`` count is
    not reported. Each other count is part of a larger one, so they must not be added up.
    """

    total_tokens: int = Field(ge=0)
    """All tokens processed: input plus output."""

    input_tokens: DefaultOnError[int | MISSING | None] = Field(default=MISSING, ge=0)
    """All input tokens, including cached input. Part of ``total_tokens``."""

    output_tokens: DefaultOnError[int | MISSING | None] = Field(default=MISSING, ge=0)
    """All generated tokens, including reasoning. Part of ``total_tokens``."""

    thought_tokens: DefaultOnError[int | MISSING | None] = Field(default=MISSING, ge=0)
    """Output tokens spent on thoughts or reasoning. Part of ``output_tokens``."""

    cached_read_tokens: DefaultOnError[int | MISSING | None] = Field(default=MISSING, ge=0)
    """Input tokens read from the prompt cache. Part of ``input_tokens``."""

    cached_write_tokens: DefaultOnError[int | MISSING | None] = Field(default=MISSING, ge=0)
    """Input tokens written to the prompt cache. Part of ``input_tokens``."""


class ModelUsage(AnnotatedObject):
    """**UNSTABLE**: One model's part of a cumulative token total."""

    model: str
    """The model that processed these tokens: the identifier used for the calls (such as
    the provider's model ID), not a display name or an alias."""

    usage: Usage
    """This model's part of the total."""


class CumulativeUsage(Usage):
    """**UNSTABLE**: Running total of tokens for a session and its subagents."""

    models: DefaultOnError[Sequence[ModelUsage] | MISSING | None] = MISSING
    """The total, split by model: one entry per model, no tokens counted twice. The
    entries add up to the total, or to less when the model of some tokens is unknown."""


class Cost(AnnotatedObject):
    """Cumulative cost of a session."""

    amount: float
    """Total cumulative cost."""

    currency: str
    """Unit of ``amount``: an ISO 4217 code such as ``USD``, or another unit such as ``credits``."""


# --- Small shared shapes ----------------------------------------------------------


class EnvVariable(AnnotatedObject):
    """An environment variable to set when launching a process."""

    name: str
    """Name of the variable."""

    value: str
    """Value of the variable."""


class HttpHeader(AnnotatedObject):
    """An HTTP header to send with requests."""

    name: str
    """Name of the header."""

    value: str
    """Value of the header."""


Role = Literal["assistant", "user"] | str
"""Sender or recipient in a conversation. Values starting with ``_`` are extensions."""


class Annotations(AnnotatedObject):
    """Hints for the client on how an object is used or displayed."""

    audience: DefaultOnError[SkipInvalidItems[Sequence[Role] | MISSING | None]] = MISSING
    """Intended recipients, such as the user or the assistant."""

    last_modified: DefaultOnError[str | MISSING | None] = MISSING
    """When the underlying resource was last modified (ISO 8601)."""

    priority: DefaultOnError[float | MISSING | None] = Field(default=MISSING, ge=0, le=1)
    """Importance from 0 (least) to 1 (most important)."""
