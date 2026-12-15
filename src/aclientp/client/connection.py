"""Client ACP Connection."""

from functools import partial
from typing import TYPE_CHECKING, Any, Self, TypeIs

from aclientp._tracing import instrument
from aclientp.agent.protocol import Agent
from aclientp.client.protocol import Client
from aclientp.connection import Connection
from aclientp.exceptions import RequestError
from aclientp.schema import (
    ArchiveSessionResponse,
    AuthenticateResponse,
    AuthStatusResponse,
    AuthStatusUpdateNotification,
    ClientMethod,
    ClientResponse,
    CloseSessionResponse,
    CreateTerminalRequest,
    DeleteSessionResponse,
    DisableProviderResponse,
    ForkSessionResponse,
    InitializeResponse,
    KillTerminalRequest,
    ListProvidersResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    LogoutResponse,
    MessageMcpNotification,
    MessageMcpRequest,
    MessageMcpResponse,
    NewSessionResponse,
    PromptResponse,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    ReadTextFileRequest,
    ReleaseTerminalRequest,
    RequestPermissionRequest,
    ResumeSessionResponse,
    RewindSessionResponse,
    SessionNotification,
    SessionOptionsResponse,
    SessionStatusResponse,
    SetProviderResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SetSessionTitleResponse,
    TerminalOutputRequest,
    UnarchiveSessionResponse,
    WaitForTerminalExitRequest,
    WriteTextFileRequest,
)
from aclientp.schema.elicitation import (
    ElicitationCompleteNotification,
    ElicitationRequest,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from anyio.abc import ByteReceiveStream, ByteSendStream
    from pydantic import BaseModel

    from aclientp.connection import StreamObserver
    from aclientp.schema import (
        ArchiveSessionRequest,
        AuthenticateRequest,
        AuthStatusRequest,
        CancelNotification,
        CloseSessionRequest,
        DeleteSessionRequest,
        DisableProviderRequest,
        ForkSessionRequest,
        InitializeRequest,
        ListProvidersRequest,
        ListSessionsRequest,
        LoadSessionRequest,
        LogoutRequest,
        NewSessionRequest,
        PromptRequest,
        QuotaStatusRequest,
        ResumeSessionRequest,
        RewindSessionRequest,
        SessionOptionsRequest,
        SessionStatusRequest,
        SetProviderRequest,
        SetSessionConfigOptionRequest,
        SetSessionModeRequest,
        SetSessionTitleRequest,
        UnarchiveSessionRequest,
    )


class ClientSideConnection(Agent):
    """Client-side connection.

    Use when you implement the Client and need to talk to an Agent.

    Args:
      to_client: factory that receives this connection and returns your Client
      input: ByteSendStream (local -> peer)
      output: ByteReceiveStream (peer -> local)
    """

    def __init__(
        self,
        to_client: Callable[[Agent], Client] | Client,
        input_stream: ByteSendStream,
        output_stream: ByteReceiveStream,
        observers: list[StreamObserver] | None = None,
    ) -> None:
        # Build client first so handler can delegate
        client = to_client if _is_client(to_client) else to_client(self)
        handler = partial(_handle_client_method, client)
        self._conn = Connection(handler, input_stream, output_stream, observers=observers)

    @property
    def connection(self) -> Connection:
        """The underlying JSON-RPC connection."""
        return self._conn

    async def _request[T: BaseModel](
        self, method: str, params: BaseModel, response_type: type[T]
    ) -> T:
        # No exclude_defaults: required fields with defaults (``mcpServers: []``,
        # discriminators like an MCP server's ``type``) must stay on the wire.
        dct = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        resp = await self._conn.request_object(method, dct)
        return response_type.model_validate(resp)

    # agent-bound methods (client -> agent)
    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return await self._request("initialize", params, InitializeResponse)

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return await self._request("session/new", params, NewSessionResponse)

    async def load_session(self, params: LoadSessionRequest) -> LoadSessionResponse:
        return await self._request("session/load", params, LoadSessionResponse)

    async def list_sessions(self, params: ListSessionsRequest) -> ListSessionsResponse:
        return await self._request("session/list", params, ListSessionsResponse)

    async def fork_session(self, params: ForkSessionRequest) -> ForkSessionResponse:
        return await self._request("session/fork", params, ForkSessionResponse)

    async def resume_session(self, params: ResumeSessionRequest) -> ResumeSessionResponse:
        return await self._request("session/resume", params, ResumeSessionResponse)

    async def close_session(self, params: CloseSessionRequest) -> CloseSessionResponse:
        return await self._request("session/close", params, CloseSessionResponse)

    async def set_session_mode(self, params: SetSessionModeRequest) -> SetSessionModeResponse:
        return await self._request("session/set_mode", params, SetSessionModeResponse)

    async def delete_session(self, params: DeleteSessionRequest) -> DeleteSessionResponse:
        return await self._request("session/delete", params, DeleteSessionResponse)

    async def archive_session(self, params: ArchiveSessionRequest) -> ArchiveSessionResponse:
        return await self._request("session/archive", params, ArchiveSessionResponse)

    async def unarchive_session(self, params: UnarchiveSessionRequest) -> UnarchiveSessionResponse:
        return await self._request("session/unarchive", params, UnarchiveSessionResponse)

    async def session_status(self, params: SessionStatusRequest) -> SessionStatusResponse:
        return await self._request("session/status", params, SessionStatusResponse)

    async def session_options(self, params: SessionOptionsRequest) -> SessionOptionsResponse:
        return await self._request("session/options", params, SessionOptionsResponse)

    async def set_session_title(self, params: SetSessionTitleRequest) -> SetSessionTitleResponse:
        return await self._request("session/set_title", params, SetSessionTitleResponse)

    async def rewind_session(self, params: RewindSessionRequest) -> RewindSessionResponse:
        return await self._request("session/rewind", params, RewindSessionResponse)

    async def auth_status(self, params: AuthStatusRequest) -> AuthStatusResponse:
        return await self._request("auth/status", params, AuthStatusResponse)

    async def quota_status(self, params: QuotaStatusRequest) -> QuotaStatusResponse:
        """**UNSTABLE**: Ask for a snapshot of the agent's quota pools."""
        return await self._request("quota/status", params, QuotaStatusResponse)

    async def list_providers(self, params: ListProvidersRequest) -> ListProvidersResponse:
        return await self._request("providers/list", params, ListProvidersResponse)

    async def set_provider(self, params: SetProviderRequest) -> SetProviderResponse:
        return await self._request("providers/set", params, SetProviderResponse)

    async def disable_provider(self, params: DisableProviderRequest) -> DisableProviderResponse:
        return await self._request("providers/disable", params, DisableProviderResponse)

    async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
        return await self._request("mcp/message", params, MessageMcpResponse)

    async def mcp_notification(self, params: MessageMcpNotification) -> None:
        dct = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        await self._conn.send_notification("mcp/message", dct)

    async def set_session_config_option(
        self, params: SetSessionConfigOptionRequest
    ) -> SetSessionConfigOptionResponse:
        method = "session/set_config_option"
        return await self._request(method, params, SetSessionConfigOptionResponse)

    async def authenticate(self, params: AuthenticateRequest) -> AuthenticateResponse:
        return await self._request("authenticate", params, AuthenticateResponse)

    async def logout(self, params: LogoutRequest) -> LogoutResponse:
        return await self._request("logout", params, LogoutResponse)

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        dct = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        # The turn's updates, sent before the response, are handled when this returns
        resp = await self._conn.request_object("session/prompt", dct)
        return PromptResponse.model_validate(resp)

    async def cancel(self, params: CancelNotification) -> None:
        dct = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        await self._conn.send_notification("session/cancel", dct)

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return await self._conn.request_object(f"_{method}", params)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        await self._conn.send_notification(f"_{method}", params)

    async def close(self) -> None:
        await self._conn.close()

    async def wait_closed(self) -> None:
        """Wait until the agent disconnected or the connection was closed."""
        await self._conn.wait_closed()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()


@instrument(r"Handle Client Method {method}")
async def _handle_client_method(  # noqa: PLR0911
    client: Client,
    method: ClientMethod | str,
    params: dict[str, Any] | None,
    is_notification: bool,
) -> ClientResponse | dict[str, Any] | None:
    """Handle client method calls."""
    match method:
        case "fs/write_text_file":
            write_file_request = WriteTextFileRequest.model_validate(params)
            return await client.write_text_file(write_file_request)
        case "fs/read_text_file":
            read_file_request = ReadTextFileRequest.model_validate(params)
            return await client.read_text_file(read_file_request)
        case "session/request_permission":
            permission_request = RequestPermissionRequest.model_validate(params)
            return await client.request_permission(permission_request)
        case "session/update":
            notification = SessionNotification.model_validate(params)
            await client.session_update(notification)
            return None
        case "terminal/create":
            create_request = CreateTerminalRequest.model_validate(params)
            return await client.create_terminal(create_request)
        case "terminal/output":
            output_request = TerminalOutputRequest.model_validate(params)
            return await client.terminal_output(output_request)
        case "terminal/release":
            release_request = ReleaseTerminalRequest.model_validate(params)
            return await client.release_terminal(release_request)
        case "terminal/wait_for_exit":
            wait_request = WaitForTerminalExitRequest.model_validate(params)
            return await client.wait_for_terminal_exit(wait_request)
        case "terminal/kill":
            kill_request = KillTerminalRequest.model_validate(params)
            return await client.kill_terminal(kill_request)
        case "elicitation/create":
            elicitation_request = ElicitationRequest.model_validate(params)
            return await client.elicitation(elicitation_request)
        case "elicitation/complete":
            complete_notification = ElicitationCompleteNotification.model_validate(params)
            await client.elicitation_complete(complete_notification)
            return None
        case "auth/status_update":
            await client.auth_status_update(AuthStatusUpdateNotification.model_validate(params))
            return None
        case "quota/status_update":
            await client.quota_status_update(QuotaStatusUpdateNotification.model_validate(params))
            return None
        case "mcp/message" if is_notification:
            await client.mcp_notification(MessageMcpNotification.model_validate(params))
            return None
        case "mcp/message":
            return await client.mcp_message(MessageMcpRequest.model_validate(params))
        case str() if method.startswith("_") and is_notification:
            await client.ext_notification(method[1:], params or {})
            return None
        case str() if method.startswith("_"):
            return await client.ext_method(method[1:], params or {})
        case _:
            raise RequestError.method_not_found(method)


def _is_client(value: object) -> TypeIs[Client]:
    """Whether ``value`` is the client itself rather than a factory making it.

    A class is a factory, although ``isinstance(cls, Client)`` holds for it (the
    protocol's runtime check only looks for the methods, which the class has too).
    """
    return not isinstance(value, type) and isinstance(value, Client)
