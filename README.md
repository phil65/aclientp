# AClientP

[![PyPI License](https://img.shields.io/pypi/l/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Package status](https://img.shields.io/pypi/status/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Monthly downloads](https://img.shields.io/pypi/dm/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Distribution format](https://img.shields.io/pypi/format/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Wheel availability](https://img.shields.io/pypi/wheel/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Python version](https://img.shields.io/pypi/pyversions/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Implementation](https://img.shields.io/pypi/implementation/aclientp.svg)](https://pypi.org/project/aclientp/)
[![Releases](https://img.shields.io/github/downloads/phil65/aclientp/total.svg)](https://github.com/phil65/aclientp/releases)
[![Github Contributors](https://img.shields.io/github/contributors/phil65/aclientp)](https://github.com/phil65/aclientp/graphs/contributors)
[![Github Forks](https://img.shields.io/github/forks/phil65/aclientp)](https://github.com/phil65/aclientp/forks)
[![Github Issues](https://img.shields.io/github/issues/phil65/aclientp)](https://github.com/phil65/aclientp/issues)
[![Github Issues](https://img.shields.io/github/issues-pr/phil65/aclientp)](https://github.com/phil65/aclientp/pulls)
[![Github Watchers](https://img.shields.io/github/watchers/phil65/aclientp)](https://github.com/phil65/aclientp/watchers)
[![Github Stars](https://img.shields.io/github/stars/phil65/aclientp)](https://github.com/phil65/aclientp/stars)
[![Github Repository size](https://img.shields.io/github/repo-size/phil65/aclientp)](https://github.com/phil65/aclientp)
[![Github last commit](https://img.shields.io/github/last-commit/phil65/aclientp)](https://github.com/phil65/aclientp/commits)
[![Github release date](https://img.shields.io/github/release-date/phil65/aclientp)](https://github.com/phil65/aclientp/releases)
[![Github language count](https://img.shields.io/github/languages/count/phil65/aclientp)](https://github.com/phil65/aclientp)
[![Github commits this month](https://img.shields.io/github/commit-activity/m/phil65/aclientp)](https://github.com/phil65/aclientp)
[![Package status](https://codecov.io/gh/phil65/aclientp/branch/main/graph/badge.svg)](https://codecov.io/gh/phil65/aclientp/)
[![PyUp](https://pyup.io/repos/github/phil65/aclientp/shield.svg)](https://pyup.io/repos/github/phil65/aclientp/)

[Read the documentation!](https://phil65.github.io/aclientp/)

**AClientP** implements the [Agent Client Protocol](https://agentclientprotocol.com)
(ACP, the protocol between code editors and AI coding agents) in typed Python: both
the agent and the client side, for the released **v1** protocol and the **draft v2**.

The name sets it apart from the other "ACP"s (Agent Communication Protocol,
Agent Connect Protocol, Agentic Commerce Protocol): **a**gent **client** **p**rotocol.

## Why another ACP library?

- **Checked against upstream.** The models are hand-written, but every release pins
  an upstream schema release (`schema/v1`, `schema/v2`) and a conformance check
  compares the models with it: fields, required/optional, nullability, limits, enums,
  union variants and methods. Known differences are documented with a reason.
- **v1 and v2.** v2 lives next to v1 (`aclientp.schema.v2`, `aclientp.v2`), and
  `RoutedAgentConnection` serves a client with the v1 or v2 agent, chosen by its
  `initialize` request, like the official TypeScript SDK's router.
- **Typed throughout.** Pydantic models, `mypy --strict`, discriminated unions with
  fallback variants that keep unknown fields (so custom and future messages survive a
  round trip).
- **Small core.** pydantic, anyio, anyenv, httpx2, structlog and upathtools; web
  servers, WebSockets and tracing are extras.

## Installation

```bash
uv add aclientp
```

| Extra | Adds |
| --- | --- |
| `websocket` | WebSocket transport |
| `http2` | HTTP/2 for the Streamable HTTP client |
| `bridge` | HTTP server transport, `aclientp-bridge`: expose a stdio agent over HTTP / WebSocket |
| `debug` | `aclientp-debug-server`: a mock agent with a web UI |
| `tracing` | logfire spans for handled v1 requests, if your program imports logfire |

logfire is opt-in: if it is only installed, aclientp doesn't load it. That includes logfire's
plugin for pydantic, which pydantic picks once per process. To record the validation of your own
models (`logfire.instrument_pydantic()`, `plugin_settings` or `[tool.logfire]`), import logfire
before aclientp or set `LOGFIRE_PYDANTIC_PLUGIN_RECORD`, e.g. to `all`.

## Quick start

### A v1 agent over stdio

```python
import anyio

from aclientp import Agent, run_agent
from aclientp.schema import (
    InitializeRequest,
    InitializeResponse,
    NewSessionRequest,
    NewSessionResponse,
    PromptRequest,
    PromptResponse,
)


class EchoAgent(Agent):
    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(protocol_version=1)

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(session_id="session-1")

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        return PromptResponse(stop_reason="end_turn")


anyio.run(run_agent, EchoAgent())
```

### Serving v1 and v2

```python
from aclientp.router import RoutedAgentConnection
from aclientp.stdio import stdio_streams


async def main() -> None:
    stdin, stdout = await stdio_streams()
    conn = RoutedAgentConnection(stdout, stdin, v1=MyV1Agent(), v2=MyV2Agent)
    await conn.wait_closed()
```

A v2 agent subclasses `aclientp.v2.agent.Agent` and overrides the methods it supports;
the rest answer `-32601`. v2 models follow the v2 patch rules: optional fields default
to `MISSING` and are left out, `None` is sent as `null`. Serialize with `to_wire` and
test fields with `is_set` (`MISSING` is truthy).

A v2 client subclasses `aclientp.v2.client.Client` and talks through
`aclientp.v2.client.ClientSideConnection`:

- `initialize` raises `ProtocolVersionError` (with `.received` and the raw `.result`)
  when the agent answers with another protocol version, e.g. a v1-only agent.
- Every typed call raises `InvalidResponseError` (a `RequestError`, code `-32603`, with
  `.method`, `.errors` and the `pydantic.ValidationError` as `__cause__`) when the peer's
  result does not match the method's schema. The agent side's calls to the client do the
  same.
- Custom (`_`-prefixed) methods and notifications take and return `JsonValue` on both
  sides; omitted params arrive as `None`.
- `supports(capabilities, "session.systemPrompt.mode.override")` tests a capability
  marker by its dotted camelCase path (omitted or `null` anywhere on the path means
  unsupported).

A v2 agent that advertises `capabilities.session` MUST deduplicate `session/prompt`
retries by `idempotencyKey`: see [Prompt retries](#prompt-retries-v2-idempotency-keys).

`spawn_stdio_transport` always reads a piped stderr in the background, so an agent
can never block on a full pipe: pass `on_stderr=` for the lines (or `log_stderr=True`),
otherwise they are discarded. To read stderr yourself, pass another `stderr=`.

`spawn_stdio_transport` passes a trimmed environment (PATH, HOME, ...; MCP practice). A
client that starts agents for a user usually wants the user's environment: pass
`env=agent_environment(extra)` (`aclientp.environment`) with `inherit_defaults=False` (it
is the complete environment). It leaves out empty credential variables (an empty
`ANTHROPIC_API_KEY` would beat the user's login), and with `use_login=True` every API-key
style variable, provider endpoint override (`ANTHROPIC_BASE_URL` ...) and provider switch
(`CLAUDE_CODE_USE_BEDROCK` ...), so the agent uses its own login with its vendor;
package-registry tokens (`NODE_AUTH_TOKEN` ...) and login tokens (`CLAUDE_CODE_OAUTH_TOKEN`)
stay. The rules apply to the agent's own variables (`extra`) too:

```python
from aclientp.environment import agent_environment
from aclientp.registry import fetch_agent

agent = await fetch_agent("claude-acp")
launch = await agent.prepare_launch()  # command + the registry entry's env
env = agent_environment(launch.env, use_login=True)
async with spawn_stdio_transport(*launch.command, env=env, inherit_defaults=False) as (
    reader,
    writer,
    _proc,
):
    ...
```

### Talking to v1 agents from a v2 client

`wrap_v1_compat` wraps any `(writer, reader)` byte streams (stdio, WebSocket, Streamable
HTTP, or in-memory) so a v2 `ClientSideConnection` can drive ACP v1 agents transparently:

```python
from aclientp import wrap_v1_compat
from aclientp.schema.v2 import Implementation, InitializeRequest
from aclientp.transports import spawn_stdio_transport
from aclientp.v2.client import ClientSideConnection


async with spawn_stdio_transport("my-agent") as (reader, writer, _proc):
    conn = ClientSideConnection(MyV2Client(), *wrap_v1_compat(writer, reader))
    init = await conn.initialize(
        InitializeRequest(protocol_version=2, info=Implementation(name="my-client", version="1.0"))
    )
```

The wrapper inspects the agent's `initialize` response (`is_v1_initialize_result`):

- **Real v2 agents** (`protocolVersion == 2` with v2's `info` object) switch both streams
  to zero-overhead pass-through.
- **v1 agents** (`protocolVersion == 1`, or v1-shaped servers echoing `2` with
  `agentInfo`/`agentCapabilities` and no `info`) are translated in both directions on raw
  JSON dicts: capabilities, config options (plus synthetic options from v1 `models`/`modes`),
  `availableCommands`, `systemPrompt` and stdio `mcpServers`, `session/resume` (mapped to
  v1 `session/load` or `session/resume` according to `replayFrom` and advertised
  capabilities), `session/list` and `session/close` fallbacks, streaming chunks, plans, tool
  calls and diffs, `session/request_permission`, `auth/login` and `auth/logout` (v1
  `authenticate` and `logout`), and `session/prompt` completion synthesized as v2
  `state_update` (`running` -> `idle` with `stopReason`/`usage` or `error`).

v2 has no capability markers for `session/list` and `session/resume` (every v2 agent has
them), so the translated `initialize` response carries what the v1 agent really supports
in `_meta["aclientp/v1Compat"]`: `protocolVersion`, its v1 `agentCapabilities` as sent, and
the booleans `load`, `resume`, `list`, `close`. `v1_compat_info()` reads it (`None` for a
native v2 agent):

```python
from aclientp import v1_compat_info

if (v1 := v1_compat_info(init)) is not None:  # a v1 agent behind the bridge
    v1.can_resume  # session/resume works (v1 session/load or session/resume)
    v1.supports_load  # session/resume with replayFrom replays the history
    v1.supports_list  # session/list works
    v1.supports_close  # session/close reaches the agent
```

Behind the bridge, what the v1 agent lacks is answered locally: `session/resume` and
`session/list` (and `auth/logout` without v1 `auth.logout`) with `-32601` (method not
found), `session/close` with an empty result. If a prompt is running, the bridge cancels it
first, and answers when it has ended (or after 10 seconds).
`session/resume` without `replayFrom` prefers v1 `session/resume` (else `session/load` with
the replay dropped); with `replayFrom` it prefers `session/load` (else `session/resume`,
which replays nothing).

### Serving v1 clients from a v2 agent

An agent written against ACP v2 (`aclientp.v2.agent`) can also serve ACP v1 clients
(such as Zed) without a separate v1 implementation. Pass only `v2` to
`RoutedAgentConnection` (or `v2_agent` to `serve()`), or wrap a v2
`AgentSideConnection`'s `(writer, reader)` streams directly with `wrap_v1_client`:

```python
from aclientp import serve, wrap_v1_client
from aclientp.v2.agent import AgentSideConnection

# Via serve() / RoutedAgentConnection (v2-only serves v2 natively and v1 through the adapter)
await serve(v2_agent=MyV2Agent)

# Or directly around a v2 AgentSideConnection's byte streams
conn = AgentSideConnection(MyV2Agent, *wrap_v1_client(writer, reader))
```

The wrapper inspects the client's `initialize` request:

- **Real v2 clients** (`protocolVersion >= 2`) switch both streams to zero-overhead
  pass-through once `initialize` succeeds.
- **v1 clients** (`protocolVersion < 2`, including legacy date strings) are translated in
  both directions on raw JSON dicts: capabilities (`loadSession`, `promptCapabilities`,
  `mcpCapabilities` incl. `acp`, `sessionCapabilities`, `authMethods`), stdio `mcpServers`,
  `configOptions` with synthesized v1 `modes` and `session/set_mode` / `current_mode_update`,
  `session/load` mapped to `session/resume` with `replayFrom: {"type": "start"}`,
  held `session/prompt` answered on `state_update: idle` (every prompt the agent accepted:
  steered or queued alike), `tool_call` / `tool_call_update` upserts and accumulated
  `tool_call_content_chunk`, `diff` tool call content reconstructed from `git_patch` hunks
  into v1 `diff` items (falling back to plain text for binary or unparseable patches),
  `plan_update` -> `plan`, `notice` and `compaction_update` rendered as `agent_message_chunk`
  text, agent-owned terminals rendered as text content on the referencing tool call, child
  subagent sessions (messages, thinking, and tool calls) folded into their parent tool call
  (or into the parent session as `agent_message_chunk` text when unlinked),
  `session/request_permission` (tool calls and commands), `mcp/message`, and elicitation.

When `RoutedAgentConnection` is given both `v1` and `v2`, the explicit `v1` agent handles
v1 clients unchanged.

### Remote agents over Streamable HTTP (experimental)

`connect_remote_transport` is the client side of ACP's remote transports (the
"Streamable HTTP & WebSocket Transport" RFD), compatible with the TypeScript SDK's
experimental server: `http(s)://` URLs use Streamable HTTP (`connect_http_transport`),
`ws(s)://` URLs the WebSocket transport (`connect_websocket_transport`, needs the
`websocket` extra). It yields byte streams like a stdio agent's:

```python
from aclientp import connect_remote_transport
from aclientp.client.connection import ClientSideConnection


async with connect_remote_transport(url, headers={"X-API-Key": key}) as (reader, writer):
    conn = ClientSideConnection(lambda agent: MyClient(), writer, reader)
    await conn.initialize(InitializeRequest(protocol_version=1))
```

Over Streamable HTTP each outgoing message is one POST, sent after the previous one was
answered, so the agent receives messages in the order they were written (a `session/cancel`
never overtakes its prompt). A slow POST delays the ones behind it, for at most the
`timeout` (30 s by default).

Serving an agent the same way (Streamable HTTP and WebSocket on one endpoint, compatible
with the TypeScript SDK's experimental clients):

```python
from aclientp import HttpTransport, serve
from aclientp.server_auth import bearer_token_auth


auth = bearer_token_auth(token)
await serve(lambda conn: MyAgent(conn), HttpTransport(host="0.0.0.0", port=8765, authenticate=auth))
```

`WebSocketTransport(host=..., port=..., authenticate=auth)` serves plain WebSocket (any
path, one JSON-RPC message per text frame).

Agents run tools on the serving machine, so every server (both transports and the
bridges) checks the handshake before any ACP message (`aclientp.server_auth`):

- Off loopback it refuses to start without `authenticate` (`InsecureServerError`; pass
  `allow_unauthenticated=True` behind an authenticating proxy). Callers it rejects get
  401. Tokens travel as `Authorization: Bearer <token>`, for WebSocket on the upgrade
  request (`connect_remote_transport(url, headers=...)`); query parameters are not
  accepted.
- Requests with an `Origin` header (browsers) get 403 unless the origin is in
  `allow_origins` (`"*"`: any). Browsers apply no CORS to WebSockets, so without this
  any web page could drive a local agent. Requests without `Origin` pass. Browsers
  cannot set headers on a WebSocket: browser clients use Streamable HTTP.

`aclientp-bridge -- my-agent --flag` serves a stdio agent this way, one subprocess per
connection (`--token` or `ACP_BRIDGE_TOKEN`, `--allow-origin`). The agent gets the
environment of the bridge, API keys included, but not `ACP_BRIDGE_TOKEN`.

For clients that only launch local agents, `aclientp-connect` relays stdio to a remote
agent (either transport, by URL scheme). Header values may reference environment
variables:

```json
{
  "command": "uvx",
  "args": ["--from", "aclientp[http2]", "aclientp-connect", "https://example.com/api/acp",
           "-H", "X-API-Key: ${MY_API_KEY}"],
  "env": { "MY_API_KEY": "..." }
}
```

## Prompt retries (v2 idempotency keys)

A v2 client sends the same `idempotencyKey` on every attempt of one `session/prompt`.
An agent advertising `capabilities.session` inserts at most one user message per key and
session, answers a retry with the original `messageId` and starts no second turn, and
recognizes the key as long as it keeps the message, across restarts. Invalid keys (empty,
over 255 characters, not a string) fail validation of `PromptRequest`, which the connection
answers with `-32602`.

`aclientp.v2.idempotency.IdempotencyStore` does the bookkeeping; give it a backend on your
session storage (anything with async `get(session_id, key)` and
`put(session_id, key, message_id)`; the default keeps records in memory):

```python
from aclientp.v2.idempotency import IdempotencyStore

store = IdempotencyStore(MySessionStorageBackend(storage))


async def prompt(self, params: PromptRequest) -> PromptResponse:
    async with store.claim(params.session_id, params.idempotency_key) as claim:
        if claim.message_id is not None:  # a retry: already inserted
            return PromptResponse(message_id=claim.message_id)
        message_id = insert_user_message(params)  # may raise: retries fail with it
        await claim.record(message_id)
    start_turn(params.session_id, message_id)
    return PromptResponse(message_id=message_id)
```

A retry that arrives while the first attempt is still inserting waits for it and gets the
same answer: its `messageId`, or its error (`-32800` if the client cancelled it). After an
error the key is unused, so the next attempt is a new submission. If the connection of the
first attempt closes, the waiting retry takes over.

`$/cancel_request` cancels the handler at whatever it awaits, but an inserted message must be
answered with its `messageId`. If inserting, `claim.record()` (with your storage) or the start
of the turn awaits something, protect the three together, or a cancellation in between leaves
an inserted message without a record, and a retry inserts it again:

```python
async def insert_and_start(claim: PromptClaim, params: PromptRequest) -> str:
    message_id = await insert_user_message(params)
    await claim.record(message_id)
    await start_turn(params.session_id, message_id)
    return message_id


async def prompt(self, params: PromptRequest) -> PromptResponse:
    async with store.claim(params.session_id, params.idempotency_key) as claim:
        if claim.message_id is not None:
            return PromptResponse(message_id=claim.message_id)
        inserting = asyncio.create_task(insert_and_start(claim, params))
        while not inserting.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(inserting)
        return PromptResponse(message_id=inserting.result())
```

Limits: `$/cancel_request` for a retry that waits, or for an attempt that still looks up its
key, ends only that request, not the prompt. A retry whose handler has not started when the
first attempt fails is a new submission.

Give each inserted message a new `messageId`, not one derived from the key alone: an agent
that has forgotten a key (e.g. of a command it does not store) inserts the prompt again. For
clients this means that a retry can run the work twice if the agent forgot the key, and
`session/resume` does not tell which keys survived: ask the user before you resend a prompt
where that matters.

Behind `wrap_v1_compat`, a retry on the same connection is answered by the bridge; a v1
agent never sees it. The bridge forgets the keys of a session that is deleted, or closed by an
agent that can neither load nor resume it.

## MCP over ACP (unstable)

`aclientp.mcp_over_acp` implements the [MCP-over-ACP RFD](https://github.com/agentclientprotocol/agent-client-protocol/blob/main/docs/rfds/mcp-over-acp.mdx)
(MCP 2026-07-28 only), modeled on the TypeScript SDK's `McpOverAcpProvider` /
`McpOverAcpCaller`. One side (usually the client) hosts MCP servers on the ACP connection
and declares them with `"type": "acp"`; the other side (usually the agent) sends MCP
requests to them as `mcp/message`. Both classes take a side connection (v1 or v2) or a
`Connection`, and keep their state per connection.

```python
from aclientp.mcp_over_acp import McpAdmission, McpOperation, McpOutcome, McpOverAcpProvider

provider = McpOverAcpProvider()


async def word_count(op: McpOperation) -> McpOutcome:  # op.session_id, op.notify(...)
    text = op.params["arguments"]["text"]
    return McpOutcome(result={"content": [{"type": "text", "text": str(len(text.split()))}]})


def admit(request: McpAdmission) -> None:  # runs before the handler
    if request.tool_name == "word_count" and request.require_session() not in open_sessions:
        request.reject_session()  # the agent gets -32602


class MyClient(Client):
    async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
        return (await provider.handle_request(self.conn, params)).to_v1()  # v2: .to_v2()


tools = provider.register_server(conn, name="tools", handler=word_count, admit=admit)
await conn.new_session(NewSessionRequest(cwd=cwd, mcp_servers=[tools.declaration]))
```

The agent side calls a declared server, naming the session and tool call when it knows
them, and passes `mcp/message` notifications on, so progress reaches the request:

```python
from aclientp.mcp_over_acp import McpOverAcpCaller

caller = McpOverAcpCaller(client_info={"name": "my-agent", "version": "1"})


class MyAgent(Agent):
    async def mcp_notification(self, params: MessageMcpNotification) -> None:
        await caller.handle_notification(self.conn, params)


outcome = await caller.request(
    conn,
    server.server_id,
    "tools/call",
    {"name": "word_count", "arguments": {"text": "a b"}},
    session_id=session_id,
    tool_call_id=tool_call_id,
    on_notification=print,
)
outcome.result if not outcome.is_error else outcome.error  # inner MCP outcome
```

Inner MCP errors (`McpProtocolError` in a handler) come back as `outcome.error`; binding
failures raise `RequestError` with the RFD's outer codes (`McpBindingErrorCode`).
Cancelling the caller sends `$/cancel_request`, which cancels the handler; disposing the
registration (`await tools.dispose()`), closing the connection or the peer's EOF cancel
it too. Not ported from the TypeScript SDK: the HTTP bridge for URL-only MCP clients.

### Serving a FastMCP server

`aclientp.mcp_fastmcp` (extra `aclientp[fastmcp]`, FastMCP 4.2.6+) serves an existing
`fastmcp.FastMCP` server (or the MCP SDK's `MCPServer`) without hand-written handlers,
like the TypeScript SDK's `fromMcpServer`. Each `mcp/message` request goes through the
server's own MCP 2026-07-28 pipeline over FastMCP's in-memory transport, so discovery,
tools, resources, prompts, progress, `subscriptions/listen` (list-changed events) and
cancellation work as over FastMCP's other transports:

```python
from fastmcp import Context, FastMCP

from aclientp.mcp_fastmcp import current_mcp_operation, fastmcp_handler

server = FastMCP("notes")


@server.tool
async def list_notes(ctx: Context) -> str:
    await ctx.report_progress(1, 2)  # reaches the caller as an mcp/message notification
    return "\n".join(notes_of(current_mcp_operation().session_id))


def admit(request: McpAdmission) -> None:  # still runs before the server sees the request
    if request.tool_name == "list_notes":
        request.require_session()


async with fastmcp_handler(server) as handler:  # runs the server and its lifespan
    notes = provider.register_server(conn, name="notes", handler=handler, admit=admit)
    await conn.new_session(NewSessionRequest(cwd=cwd, mcp_servers=[notes.declaration]))
    ...
```

`current_mcp_operation()` gives a tool the ACP `session_id` / `tool_call_id` of its
request. A tool cannot reject a request for its session (FastMCP turns what it raises
into a tool error result): do that in `admit`. Without `async with`, the handler starts
the server on its first request; `await handler.aclose()` stops it.

## Message ordering

Incoming requests and notifications are handled concurrently, each in its own task,
started in the order they arrived. One guarantee holds on both sides (client and agent)
and for every transport, since they all feed the same connection:

**A request returns, or raises the peer's error, only once the notifications received
before its response have been handled.** What the peer sent before answering (a turn's
or a replay's updates, the first updates of a new session, a `session/cancel` before a
permission answer) is visible when the call returns.

- Not waited for: the notification the calling task itself is handling (a notification
  handler that sends a request does not wait for itself), and notifications received
  after the response.
- "Received" is the order the connection reads messages in. stdio and WebSocket keep
  the sender's order; over Streamable HTTP, messages on different SSE streams (e.g. a
  `session/load` answered on the connection stream while its replay goes to the
  session stream) arrive in the order the network delivers them.
- A notification handler must not wait for something the caller of a later request
  only does after that request returns: that would deadlock.

`Connection.wait_for_notifications()` still waits for everything received so far.

## Staying in sync with upstream

```bash
uv run python -m aclientp.schema_reference latest           # pinned vs newest tag
uv run python -m aclientp.schema_reference sync --dry-run   # changelog of the newest tag
uv run python -m aclientp.schema_reference sync             # pin it
uv run python -m aclientp.schema_reference check            # models vs pinned schema
uv run python -m aclientp.schema_reference refs             # changes in reference implementations
```

Use `--protocol 2` for v2, and `check --root DIR` to check against another directory of
references (e.g. a downloaded tag). The check compares fields, required/optional,
nullability, limits (also behind `$ref`s), enums, union variants and methods, and probes
`not` and `if`/`then` constraints with payloads upstream rejects (the models must reject
them too). `schema/<version>/conformance.toml` lists renames and known differences; the
test suite runs the same check, so undocumented drift fails CI.
`schema/references.toml` pins reference implementations (the official TypeScript SDK
and claude-agent-acp) by commit; `refs` lists the upstream commits since each pin with
a compare link.

The official Python SDK is pinned in `schema/references.toml` as well (last reviewed
`fe8b042`, 2026-12-25): `refs` lists its commits since, so check them for bug fixes
(transport, connection lifecycle, deserialization) when moving schema pins. Moving the
pin with `refs --update python-sdk` records the next review.

### Lenient deserialization

The schema marks fields whose bad values must not fail a whole message
(`x-deserialize-default-on-error`, `-skip-invalid-items`, `-default-on-null`). The
models carry matching markers from `aclientp.schema.lenient` (`DefaultOnError`,
`SkipInvalidItems`, `DefaultOnNull`), so a message from a newer peer still parses: an
unknown tool kind or status, a malformed `_meta`, an unknown content block, config
option or auth method type is replaced by the default or dropped, not the whole
`session/update`, `session/new` or `initialize`. Invalid model instances built by local
code still raise. The check compares the markers with the annotations, so new ones
upstream show up as drift.

## Status

v1 follows `schema-v1.39.1`, v2 follows the draft `schema-v2.0.0-beta.9` (pinned in
`schema/v1/VERSION` and `schema/v2/VERSION`). The v2 API is **unstable** and follows the
draft as it changes.
