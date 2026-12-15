"""Message schema definitions."""

from typing import Annotated, Any, Literal

from pydantic import Field

from aclientp.schema.agent_requests import AgentRequest
from aclientp.schema.agent_responses import AgentResponse
from aclientp.schema.base import Schema
from aclientp.schema.client_requests import ClientRequest
from aclientp.schema.client_responses import ClientResponse
from aclientp.schema.common import Error
from aclientp.schema.lenient import OPEN_UNION
from aclientp.schema.notifications import (
    CancelNotification,
    SessionNotification,
)


AgentMethod = Literal[
    "auth/status",
    "authenticate",
    "initialize",
    "logout",
    "mcp/message",
    "providers/disable",
    "providers/list",
    "providers/set",
    "quota/status",
    "session/archive",
    "session/cancel",
    "session/close",
    "session/delete",
    "session/fork",
    "session/list",
    "session/load",
    "session/new",
    "session/options",
    "session/prompt",
    "session/resume",
    "session/rewind",
    "session/set_config_option",
    "session/set_mode",
    "session/set_title",
    "session/status",
    "session/unarchive",
]
"""Methods handled by the agent."""

ClientMethod = Literal[
    "auth/status_update",
    "elicitation/complete",
    "elicitation/create",
    "fs/read_text_file",
    "fs/write_text_file",
    "mcp/message",
    "quota/status_update",
    "session/request_permission",
    "session/update",
    "terminal/create",
    "terminal/kill",
    "terminal/output",
    "terminal/release",
    "terminal/wait_for_exit",
]
"""Methods handled by the client."""

ProtocolMethod = Literal["$/cancel_request"]
"""Methods either side may send."""

ProxyMethod = Literal["proxy/initialize", "proxy/successor"]
"""**UNSTABLE**: Methods handled by proxies in a proxy chain."""


class JsonRPCMessage(Schema):
    """JSON-RPC 2.0 message."""

    jsonrpc: Literal["2.0"] = Field(default="2.0", init=False)
    """JSON RPC Messsage."""


class ClientNotificationMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    method: AgentMethod | str
    """Method name."""

    params: Annotated[CancelNotification | Any | None, OPEN_UNION] = None
    """Agent notification parameters."""


class ClientResponseMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    id: int | str | None = None
    """JSON RPC Request Id."""

    result: Annotated[ClientResponse | Any, OPEN_UNION]
    """All possible responses that a client can send to an agent.

    This enum is used internally for routing RPC responses. You typically won't need
    to use this directly - the responses are handled automatically by the connection.
    These are responses to the corresponding `AgentRequest` variants."""


class AgentResponseMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    id: int | str | None = None
    """JSON RPC Request Id."""

    result: Annotated[AgentResponse | Any, OPEN_UNION]
    """All possible responses that an agent can send to a client.

    This enum is used internally for routing RPC responses. You typically won't need
    to use this directly - the responses are handled automatically by the connection.
    These are responses to the corresponding `ClientRequest` variants."""


class ClientRequestMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    id: int | str | None
    """JSON RPC Request Id. Required on requests; ``null`` is allowed but discouraged."""

    method: AgentMethod | str
    """Method name."""

    params: Annotated[ClientRequest | Any | None, OPEN_UNION] = None
    """Client request parameters."""


class AgentRequestMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    id: int | str | None
    """JSON RPC Request Id. Required on requests; ``null`` is allowed but discouraged."""

    method: ClientMethod | str
    """Method name."""

    params: Annotated[AgentRequest | Any | None, OPEN_UNION] = None
    """Agent request parameters."""


class AgentNotificationMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    method: ClientMethod | str
    """Method name."""

    params: Annotated[SessionNotification | Any | None, OPEN_UNION] = None
    """Agent notification parameters."""


class ErrorMessage(JsonRPCMessage):
    """A message (request, response, or notification) with `"jsonrpc": "2.0"`.

    Specified as
    [required by JSON-RPC 2.0 Specification][1].

    [1]: https://www.jsonrpc.org/specification#compatibility
    """

    id: int | str | None = None
    """JSON RPC Request Id."""

    error: Error
