"""Route an agent's client connection to its ACP v1 or v2 implementation.

The router owns the connection until a valid ``initialize`` request arrives. Before
that, notifications are ignored, other requests get ``-32600``, and a JSON-RPC batch
gets a single ``-32600``. ``initialize`` selects the highest configured version at or
below the requested one (v1-only endpoints keep the legacy fallback to v1; v2-only
endpoints serve v1 clients through :mod:`aclientp.v1_adapter`); the selected
implementation then handles ``initialize`` and every later message. A connection is
never re-routed.

Mirrors ``AgentProtocolRouter`` of the pinned TypeScript SDK
(``schema/references.toml``).
"""

from typing import TYPE_CHECKING, Any

from aclientp.agent.connection import AgentSideConnection as V1AgentSideConnection
from aclientp.connection import Connection, current_request_id, is_request_id
from aclientp.exceptions import RequestError
from aclientp.schema import InitializeRequest as V1InitializeRequest
from aclientp.schema.lenient import coerce_protocol_version, is_protocol_version
from aclientp.task import DebuggingMessageStateStore
from aclientp.v1_adapter import _V1AdapterBridge, _wrap_v1_client_with_bridge
from aclientp.v2.agent import AgentSideConnection as V2AgentSideConnection, parse_initialize


if TYPE_CHECKING:
    from collections.abc import Callable

    from anyio.abc import ByteReceiveStream, ByteSendStream

    from aclientp.agent.protocol import Agent as V1Agent
    from aclientp.connection import MethodHandler, StreamObserver
    from aclientp.v2.agent import Agent as V2Agent


class RoutedAgentConnection:
    """A client connection served by the v1 or the v2 agent, chosen on ``initialize``."""

    def __init__(
        self,
        input_stream: ByteSendStream,
        output_stream: ByteReceiveStream,
        *,
        v1: Callable[[V1AgentSideConnection], V1Agent] | V1Agent | None = None,
        v2: Callable[[V2AgentSideConnection], V2Agent] | V2Agent | None = None,
        observers: list[StreamObserver] | None = None,
        debug_file: str | None = None,
    ) -> None:
        """Start routing a connection.

        Args:
            input_stream: Stream to the client.
            output_stream: Stream from the client.
            v1: The v1 agent, or a factory receiving its connection.
            v2: The v2 agent, or a factory receiving its connection.
            observers: Observers of the raw messages.
            debug_file: File to log every message to, as ``AgentSideConnection`` does.
        """
        if v1 is None and v2 is None:
            msg = "configure at least one of the v1 and v2 agents"
            raise ValueError(msg)
        self._v1 = v1
        self._v2 = v2
        self._target: MethodHandler | None = None
        self._protocol_version: int | None = None
        self.v1_side: V1AgentSideConnection | None = None
        self.v2_side: V2AgentSideConnection | None = None
        self._v1_adapter_bridge: _V1AdapterBridge | None = None
        if v1 is None and v2 is not None:
            input_stream, output_stream, self._v1_adapter_bridge = _wrap_v1_client_with_bridge(
                input_stream, output_stream
            )
        store = DebuggingMessageStateStore(debug_file=debug_file) if debug_file else None
        self._conn = Connection(
            self._route,
            input_stream,
            output_stream,
            state_store=store,
            observers=observers,
            reject_batches=True,
        )

    @property
    def protocol_version(self) -> int | None:
        """The selected protocol version; ``None`` until ``initialize`` arrived."""
        if self._v1_adapter_bridge is not None and self._v1_adapter_bridge.mode == "v1":
            return 1
        return self._protocol_version

    @property
    def connection(self) -> Connection:
        """The underlying JSON-RPC connection."""
        return self._conn

    async def _route(self, method: str, params: Any, is_notification: bool) -> Any:
        if self._target is not None:
            return await self._target(method, params, is_notification)
        if is_notification:
            return None
        if method != "initialize":
            details = f"the connection must be initialized before {method!r}"
            raise RequestError.invalid_request({"details": details})
        requested = _requested_version(params)
        if self._uses_v2(requested):
            # Checked before routing, as in the TypeScript SDK: a rejected `initialize`
            # leaves the connection unrouted, so the client may send it again.
            if not is_request_id(current_request_id.get()):
                details = "ACP v2 request IDs must be strings or integers"
                raise RequestError.invalid_request({"details": details})
            parse_initialize(params)
        else:
            V1InitializeRequest.model_validate(params)
        self._target = self._select(requested)
        return await self._target(method, params, is_notification)

    def _uses_v2(self, requested: int) -> bool:
        return self._v2 is not None and requested >= V2AgentSideConnection.PROTOCOL_VERSION

    def _select(self, requested: int) -> MethodHandler:
        if self._v2 is not None and self._uses_v2(requested):
            side = V2AgentSideConnection.on_connection(self._conn, self._v2)
            self.v2_side, self._protocol_version = side, side.PROTOCOL_VERSION
            return side.handle
        if self._v1 is not None:
            # v1 negotiates down itself; keep v1's handling of batches (skipped).
            self._conn.reject_batches = False
            self.v1_side, handler = V1AgentSideConnection.on_connection(self._conn, self._v1)
            self._protocol_version = 1
            return handler
        supported = [V2AgentSideConnection.PROTOCOL_VERSION]
        raise RequestError.unsupported_protocol_version(requested, supported)

    async def close(self) -> None:
        """Close the connection."""
        await self._conn.close()

    async def wait_closed(self) -> None:
        """Wait until the client disconnected or the connection was closed."""
        await self._conn.wait_closed()


def _requested_version(params: Any) -> int:
    version = params.get("protocolVersion") if isinstance(params, dict) else None
    version = coerce_protocol_version(version)  # Like the v1 model: date strings are 0
    if not is_protocol_version(version):
        raise RequestError.invalid_params({"protocolVersion": version})
    return version
