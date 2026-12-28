# Changelog

## Unreleased

- `wrap_v1_compat`: a v1 agent is told that the client takes context compactions
  (`session.compaction`), as v2 has them without a capability. The agent's `compaction_update`
  and `compaction_summary_chunk` reach the v2 client as they are. Before, an agent fell back to
  its own form (the Claude adapter: a tool call).
- Faster start: each model is built on its first use, which saves about a fifth of the CPU time
  until an agent answers `initialize`.
- Changed: logfire is opt-in. If it is only installed, aclientp no longer imports it, which saves
  about a third of the time to import aclientp. Spans for handled v1 requests are there once the
  program itself imports logfire. A program that imports aclientp before logfire has no logfire
  plugin for pydantic, which also counts for its own models (`logfire.instrument_pydantic()`,
  `plugin_settings`, `[tool.logfire]`): import logfire first, or set
  `LOGFIRE_PYDANTIC_PLUGIN_RECORD`, e.g. to `all`.
- Fixed (`aclientp.v2.idempotency`): a `session/prompt` retry that waits for the first attempt
  with its `idempotencyKey` gets the same answer if that one fails, as v2 requires: e.g.
  `-32800` for a held prompt that the client cancelled. Before, the retry took over and
  inserted the prompt. It still takes over if the connection of the first attempt closes.
- Fixed (`wrap_v1_compat`): a prompt retry with the same `idempotencyKey` on the same
  connection is answered with the first `messageId`. Before, a v1 agent ran the prompt again,
  or the retry was refused as steering while the turn was running.
- Streamable HTTP client: a connection no longer ends with the 99th session. The stream of a
  session is ended 5 seconds after its `session/close` or `session/delete` was answered, and
  the transport's own HTTP client has no limit of 100 connections anymore (over HTTP/1.1 every
  open session keeps one). A client passed in keeps its limits.
- `v1_adapter`: a v1 client that cancels its `session/prompt` request (e.g. the task that waits
  for `prompt()`) stops the turn of a v2 agent, which gets a `session/cancel`.
- `wrap_v1_compat`: an HTTP MCP server without `headers` reaches a v1 agent with an empty list,
  as v1 requires the field. Agents that check it refused `session/new`.
- `FastMCPHandler`: cancelling the first request while the server still starts no longer closes
  the handler for good.
- `ACPRequests.create_terminal` / `run_command`: cancelled while the client creates the
  terminal, they release it instead of leaving the command running. The cancellation waits up
  to 5 seconds for the client's answer, which has the ID.
- The bridges, the HTTP server and `aclientp-connect` put large messages together in linear
  time: one of 40 MiB blocked the event loop for several seconds.
- Works with the next stdiorpc version, whose `flush()` raises a `TimeoutError` instead of a
  `ChannelClosedError` if the peer reads nothing for 5 seconds: a stdio connection still ends
  with a `ConnectionError` then.
- Fixed (`wrap_v1_compat`): the old and new text of a v1 agent's diffs reach the client, as a
  `git_patch` in `Diff.patch`. Before, a tool call or permission request showed only the path
  of the file that changed. The work for a patch is limited: after that, the rest of a very
  large file counts as changed.
- Fixed (`wrap_v1_compat`): login to a v1 agent. `auth/login` and `auth/logout` are sent as
  v1's `authenticate` and `logout` (an agent without `auth.logout` never sees the latter: it
  is answered `-32601`), and terminal auth methods keep their `args` and `env`.
- Fixed (`wrap_v1_compat`): message chunks of a v1 agent that sends no `messageId` get a new
  one for each message, not for each turn. Before, a replay joined all user messages and all
  agent messages, and the text before and after a tool call was one message. The made-up IDs
  (of prompts, too) differ between connections: after a restart and `session/resume`, new
  messages no longer replace or extend old ones in the client.
- Fixed (`wrap_v1_compat`): `session/close` for a v1 agent without it cancels the running
  prompt and answers after its end (after 10 seconds if the agent does not react). Before,
  the agent kept working, and its updates still arrived.
- `v1_adapter`: a v1 client sees the user messages of others: of another client on the same
  session, or inserted by the agent. Before, every live `user_message` was dropped; now only
  the echo of the client's own prompts is (told by the `messageId` of the prompt's response).
- `v1_adapter`: a prompt that waits behind another turn is no longer answered with the end of
  that turn, and one steered into a turn that ends before the prompt's response is answered
  (it hung).
- `v1_adapter`: the subagents of a subagent are folded into the session that the v1 client
  knows, like those of the session itself: their output goes into the tool call of the outer
  subagent (or is sent as messages without one), and their permission requests arrive under
  the client's session. Before, all of it had the ID of a session that the client never saw.
- `v1_adapter`: a session that a v1 client loads again on the same connection is replayed like
  the first time. Before, tool calls were not announced (`tool_call`), the text of subagents
  was there twice, and finished compactions were missing. If the agent refuses the load, a
  running turn goes on with everything it has sent, also between the load and the refusal.
- v1 agents can clear a session's title and `updatedAt` and the `cumulativeUsage`: a field
  explicitly set to `None` in `SessionInfoUpdate` or `UsageUpdate` is sent as `null`. Before, it
  was left out, which means "unchanged". Leave a field out to keep its value. A received field
  with an invalid value is no longer in `model_fields_set`, so it doesn't read as cleared.
- The error for invalid params lists at most 20 validation errors, plus their number as
  `errorCount`. Before, a list with 100,000 invalid items gave an answer of 14 MB.
- `HttpTransport`: a request that needs a session but names none, neither in the header nor in
  the params, is answered with 400 for `session/set_title`, `session/rewind`, `tool_call/cancel`
  and the other newer methods too, as in the TypeScript and Python SDKs.
- Schema sync to `schema-v1.39.1` and `schema-v2.0.0-beta.9`: only descriptions changed, no
  model changes.
- `spawn_stdio_transport`: messages of the agent may have 64 MiB (`max_message_bytes`), before
  16 MiB. A larger one ends the connection with a warning in the log, so waiting requests fail;
  before, it was dropped silently, and the request it answered hung.
- `WebSocketTransport`, `HttpTransport` and the bridges accept WebSocket messages of 64 MiB, as
  the client does. Before, 1 MiB (16 MiB with `HttpTransport`) closed the connection.
- `HttpTransport` and `aclientp-bridge` shut down while clients are attached: the shutdown ends
  their streams instead of waiting until they leave.
- Streamable HTTP client: when a server rejects `initialize` but keeps the connection
  (`Acp-Connection-Id` on the error, as the TypeScript SDK 2.16 server does), a repeated
  `initialize` is sent on that connection, and closing ends it. Before, the retry opened a
  second connection and the first one stayed open on the server.
- `AcpHttpServer`, `HttpTransport` and `aclientp-bridge`: the connection of an HTTP client that
  is gone without a `DELETE` ends after `idle_timeout` seconds (600; `None` or 0: never;
  bridge: `--idle-timeout`) without an open SSE stream or a `POST`, also during a prompt.
  Before, its agent ran until the server stopped.
- Schema sync to `schema-v1.39.0` and `schema-v2.0.0-beta.8`:
  - **Breaking**: session rewind is v2-only (upstream #3138: a v1 client cannot tell
    rewind positions apart, because a v1 agent may omit live user messages). Gone from
    v1: `rewind_session()` on `ClientSideConnection` and the `Agent` protocol,
    `RewindSessionRequest` / `RewindSessionResponse` (also from the `aclientp` top-level
    exports), `SessionRewound`, `SessionRewindCapabilities`, `CursorRewindCapabilities`,
    `ClientSessionCapabilities.rewind` and `CursorCapabilities.rewind`. A v1 agent
    answers `session/rewind` with `-32601`; the v1 models reject a `session_rewound`
    update. Session cursors and forking at a cursor stay in v1. The v2 side
    (`aclientp.v2`, `aclientp.schema.v2`) is unchanged.
  - Token usage (upstream #3129) is in both schema releases as implemented in 0.19.0, so
    it is no longer a known difference. What remains listed in
    `schema/v*/conformance.toml` is the removed end-of-turn `usage`, kept readable.
  - Session options are stable (upstream #3133): `session/options`, the agent's `options`
    capability and `configOptions` on `session/new`, `session/resume` and v1
    `session/load` lose their unstable label. `configOptions` on `session/fork` stays
    unstable with the method.
- Registry: binary agents are installed with all files of their archive, and `cmd` is the path
  inside it. Before, only the first file with the name of `cmd` was kept, so agents that ship
  more than one file (such as `junie`) could not start. The files are in `files/` of the
  release's cache directory; installations of earlier versions are downloaded again. Older
  releases of an agent are removed once they were not started for two weeks, no longer right
  after an update, when they may still be running.
- Schema sync to `schema-v1.38.0` and `schema-v2.0.0-beta.7`:
  - Session rewind (unstable, v1 and v2): `session/rewind` as `rewind_session()` on all
    four connections (`RewindSessionRequest` / `RewindSessionResponse`; an agent that does
    not implement it answers `-32601`), the `session_rewound` update (`SessionRewound`),
    the client capability `session.rewind` (`SessionRewindCapabilities`) and `rewind` on a
    cursor's capabilities (`CursorRewindCapabilities`). An agent sends `session_rewound`
    and advertises `rewind` on cursors only to a client that advertised `session.rewind`
    (on v1 together with `session.cursors`). `wrap_v1_adapter` drops `session_rewound`
    like `cursor_update`: a v1 client behind it gets no cursors.
  - `QuotaPool.url` (unstable, v1 and v2): the page where the user can see or manage the
    pool's usage. A link from the agent: open it only on a user action, safe schemes only.
- `HeadlessACPClient`, `DefaultACPClient` and `NoOpClient` grant a permission with
  `allow_once` if it is offered, else `allow_always`, and answer `cancelled` without either.
  Before, the first two selected the first option, even a reject.
- Token usage ahead of its schema release (unstable, v1 and v2; upstream #3129, merged
  after `schema-v1.38.0` / `schema-v2.0.0-beta.7`, listed as known differences in
  `schema/v*/conformance.toml`):
  - New `token_usage` update (`TokenUsage`: `usage`, optional `model`): new usage, usually
    of one completed model call, sent before the turn ends and not replayed. Clients add
    the updates up for a turn or a subagent. A v1 agent sends it only to a client that
    advertised `clientCapabilities.session.tokenUsage` (`TokenUsageCapabilities`); v2 has
    no capability for it.
  - `UsageUpdate.cumulative_usage` (`CumulativeUsage`: the `Usage` counts plus `models`, a
    `ModelUsage` per model): the agent's running total for the session and its subagents.
    A patch field in both versions; each value replaces the last, clients do not add them
    up.
  - **Breaking** for typed code: `Usage.input_tokens` / `Usage.output_tokens` are optional
    (v1 `None`, v2 `MISSING` when not reported); only `total_tokens` is required.
  - Upstream removed the unstable `usage` of the v1 `session/prompt` response and of the
    idle state (v2 `state_update`, and the idle work state of a `subagent_update`).
    `PromptResponse.usage` and `IdleStateUpdate.usage` stay readable and writable here for
    agents and clients that still use them; new agents report `token_usage` instead.
  - `wrap_v1_adapter`: passes `token_usage` on only to a v1 client that advertised
    `session.tokenUsage` (a subagent session's on its parent session, the closest one a
    v1 client can see), and carries `cumulativeUsage` on its full v1 `usage_update`s
    (`null` when cleared). An agent in transition sends `token_usage` and the removed
    idle `usage`: a v1 client that got `token_usage` in a turn gets no `usage` on that
    turn's `session/prompt` response, so it does not count the tokens twice.
  - `wrap_v1_compat`: passes a v1 agent's `token_usage` on, and does the same the other
    way round: a turn that had `token_usage` gets no `usage` on the idle state made from
    the v1 `session/prompt` response.
  - A typed v1 agent cannot send `cumulativeUsage: null` (v1 models are sent without
    `None` fields); a v1 client tells an omitted total from a cleared one by
    `"cumulative_usage" in update.model_fields_set`.
- Fixed (`wrap_v1_compat`): a v1 agent never saw the client's capabilities or name,
  because the v2-shaped `initialize` request went out unchanged. It now also carries v1's
  `clientCapabilities` and `clientInfo`: the client's `auth.terminal`, `elicitation` and
  `session.promptSuggestions`, plus what a v2 client always handles: `session.tokenUsage`,
  `session.notices`, `session.configOptions.boolean` and `plan` (so a v1 agent sends
  `token_usage`, `notice` and ID-addressed `plan_update` / `plan_removed`); `fs` and
  `terminal` are `false`. An agent that refuses the extra fields (`-32602` / `-32600`) is
  asked again with the request as the client wrote it. The repeated request waits for a
  write of the client that is under way (one `send()` at a time on the agent's stream),
  and a refusal that is the agent's last output before it exits reaches the client as
  the error it is.
- Fixed (`AcpHttpServer`): a client that went away before the headers of an SSE `GET`
  were sent left its stream marked as having a receiver, so every later `GET` of that
  stream was refused with 409. The response gives the slot back however it ends (after
  the same fix in the official Python SDK, #229).
- Reference pins moved: TypeScript SDK 2.15.0, claude-agent-acp 0.117.1 (now with
  `session/rewind`), Python SDK reviewed up to `cd8df6c` (2026-12-15).
- `wrap_v1_compat`: the translated `initialize` response of a v1 agent carries the agent's
  real session support in `_meta["aclientp/v1Compat"]` (`aclientp.v1_compat.V1_COMPAT_META_KEY`):
  `protocolVersion`, its v1 `agentCapabilities` as sent, and the booleans `load`, `resume`,
  `list`, `close`. v2 has no markers for `session/list` / `session/resume`, so before, a
  client learned that a v1 agent can't resume only from a refused `session/resume`. New
  `v1_compat_info(init)` returns it as a `V1CompatInfo` (`supports_load`,
  `supports_resume`, `supports_list`, `supports_close`, `can_resume`), `None` for native v2
  agents.
- **Behaviour change** (`wrap_v1_compat`): `session/list` on a v1 agent without
  `sessionCapabilities.list` is answered with a `-32601` (method not found) error instead
  of an empty list, so "no list" and "no sessions" differ (as with `session/resume`).
  `ClientSideConnection.list_sessions()` raises `RequestError` there; check
  `v1_compat_info(init).supports_list` first or catch it.
- New `aclientp.environment.agent_environment()`: the complete environment for a local agent
  process (the user's environment plus the agent's own variables), for clients that start
  agents for a user (`spawn_stdio_transport` alone passes a trimmed environment). Empty
  credential and login-token variables (`ANTHROPIC_API_KEY=` ...) are always left out, so an
  agent uses its login instead of an empty key; `use_login=True` leaves out every credential
  variable, provider endpoint override (`ANTHROPIC_BASE_URL`, `AZURE_OPENAI_ENDPOINT`, ...;
  not `PLAYWRIGHT_BASE_URL`) and provider switch (`CLAUDE_CODE_USE_BEDROCK`, ...), so the
  agent uses its own login with its vendor (login tokens such as `CLAUDE_CODE_OAUTH_TOKEN`
  are kept); `drop=` names variables never passed. The rules apply to the agent's own
  variables (`extra`) too. On Windows names compare case-insensitively and the result has
  each name once. Rules: `is_credential_var()` (`*_API_KEY`, `*_AUTH_TOKEN`,
  `*_ACCESS_TOKEN`, `*_SECRET_KEY`, `*_SECRET_ACCESS_KEY`, `*_ACCESS_KEY_ID`,
  `*_SESSION_TOKEN`, `API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`; package-registry tokens like
  `NODE_AUTH_TOKEN` are not), `is_endpoint_var()`, `is_provider_switch_var()`.
- `spawn_stdio_transport(..., inherit_defaults=False)` and `StdioRpcConnection.spawn(...,
  inherit_defaults=False)`: `env` is the complete environment, without
  `default_environment()` underneath (so a name `agent_environment()` left out stays out);
  `env` is then required. On Windows the merge with the defaults compares names
  case-insensitively (`Path` replaces the default `PATH`).
- Registry: `RegistryAgent.prepare_launch()` returns an `AgentLaunch` with the command and
  the distribution's `env` (which `prepare()` leaves out). uvx agents are no longer pinned
  to `--python 3.13` (also not in `UvxDistribution.format_args()`): uv picks an interpreter
  that fits the package; `prepare(python=...)` pins one.
- Registry: an npx distribution's command names the runner by its full path. On Windows,
  npm's `npx` is `npx.cmd`, which CreateProcess doesn't find by the bare name `npx`, so
  registry agents run through npx failed to spawn; the lookup there searches only
  absolute PATH entries (not the working directory).
- `v1_adapter` fixes: a v1 `session/prompt` no longer hangs when the v2 agent ends the
  prompt's work (`running` then `idle`) before its `session/prompt` response, which v2
  allows; the ack then answers it with that `idle`. A prompt the v2 agent cancels before
  insertion (`-32800` after `session/cancel`) reaches the v1 client as
  `stopReason: "cancelled"` instead of a JSON-RPC error.
- `v1_compat`: `session/cancel` (and `session/close`) cancels the v1 agent's pending
  `session/request_permission` requests with `$/cancel_request` to the v2 client, as a v2
  agent must; the client's `-32800` reaches the v1 agent as the `cancelled` outcome.
  Before, the v1 agent waited for the client's answer and the v2 client for the agent's
  cancellation, so a cancelled turn with an open permission prompt never ended.
- Schema sync to `schema-v1.37.0` and `schema-v2.0.0-beta.6`:
  - Quota status (**unstable**, both versions): `quota/status` (agent method,
    `quota_status` on the agent protocols, sent by both client connections),
    `quota/status_update` (client notification, `quota_status_update` on both agent
    connections and client protocols), `AgentCapabilities.quota`, the `QuotaPool` /
    `QuotaMeter` models, and the error codes `QUOTA_EXCEEDED` (`-32003`) and `OVERLOADED`
    (`-32004`). v2 `ErrorData` gains `QuotaExceededErrorData`; custom error data stays
    whole (all of its fields are optional, so it matches any object).
  - v2 `UsageUpdate.used` / `size` are patch fields (optional; omitted keeps the last
    value, `None` clears it). **Breaking** for code that reads them as `int`.
    `v1_adapter` keeps the reported usage per session and sends v1 a full update once
    `used` and `size` are known (v1 needs both), with `cost` and a patched `_meta`.
  - Stabilized upstream, wire unchanged: auth status, session titles, the `speed` config
    option category.
  - `v1_adapter` passes the `quota` capability to v1 clients; `v1_compat` passes `quota`
    and `auth.status` (it dropped `auth.status` before) to v2 clients.
- MCP-over-ACP (**breaking**, upstream #3093): binding failures use general ACP codes,
  as the TS SDK 2.14.0 does: `-33000` -> `-32004` (Overloaded), `-33001` -> `-32002`
  (Resource not found), `-33002` -> `-32603` (Internal error). `McpBindingErrorCode`
  members renamed to `OVERLOADED`, `RESOURCE_NOT_FOUND`, `INTERNAL_ERROR`.
- Reference pins moved: TypeScript SDK 2.14.0 (`e05447b`), claude-agent-acp 0.116.0
  (`3c7a142`), Python SDK `3399c42` (no changes in the watched paths).

- `v1_adapter`: a v2 agent's `user_message` / `user_message_chunk` reaches a v1 client only
  during a `session/load` replay. v2 agents echo every inserted prompt (the v2 prompt
  lifecycle, and prompt delivery below); a v1 client shows its own prompts itself, so
  the echo appeared twice.
- v2 prompt delivery (**unstable**, upcoming upstream #1261): `PromptRequest.delivery`
  (`"steer"` inserts the message into the running turn at the next safe point, `"queue"`
  holds it for a new turn after `idle`; a closed enum, so another value is `-32602`) and
  `PromptCapabilities.delivery` (`PromptDeliveryCapabilities` with `steer` / `queue`).
- New `aclientp.v1_adapter` (re-exported as `wrap_v1_client` from `aclientp`):
  bidirectional ACP v1 <-> v2 byte-stream adapter for the agent side so an ACP v2 agent
  (`aclientp.v2.agent`) can transparently serve ACP v1 clients without a separate v1
  implementation, switching to pass-through for v2 clients. Reconstructs v2 `git_patch`
  tool call diffs into v1 `diff` content items (add/delete/modify/move/copy, with plain-text
  fallback for binary or unparseable patches), renders `notice` and `compaction_update`
  lifecycle events as `agent_message_chunk` text, and folds child subagent messages,
  thinking, and tool call start/end lines into the parent tool call (or parent session when
  unlinked). `RoutedAgentConnection` (and `serve(v2_agent=...)`) now serves v1 clients
  through this adapter whenever only a v2 agent is configured (keeping the explicit v1
  agent path unchanged when one is given). See "Serving v1 clients from a v2 agent" in
  the README.
- New `aclientp.v1_compat` (re-exported as `wrap_v1_compat` and `is_v1_initialize_result`
  from `aclientp`): bidirectional ACP v1 <-> v2 byte-stream adapter so a v2
  `ClientSideConnection` can transparently drive v1 agents over any transport (stdio,
  WebSocket, Streamable HTTP, or in-memory), switching to pass-through for real v2 agents.
  See "Talking to v1 agents from a v2 client" in the README.

## 0.6.0

- **Security (behaviour change):** the ACP servers check the handshake before any ACP
  message (new `aclientp.server_auth`):
  - `WebSocketTransport` had no authentication at all: it gains `authenticate` (e.g.
    `bearer_token_auth(token)`, checked on the upgrade request's
    `Authorization: Bearer` header; 401 otherwise), `allow_origins` and
    `allow_unauthenticated`.
  - Browser requests are refused (403) unless their `Origin` is in `allow_origins`, on
    `WebSocketTransport` and on `AcpHttpServer` / `HttpTransport` (HTTP requests and
    WebSocket upgrades; until now CORS only hid responses, and WebSocket upgrades from
    any page were accepted). Browsers apply no CORS to WebSockets, so any web page could
    connect to a local agent (cross-site WebSocket hijacking). Requests without `Origin`
    (non-browser clients) pass.
  - `WebSocketTransport`, `HttpTransport` and both bridges refuse to start on a
    non-loopback host without authentication (`InsecureServerError`, a `ValueError`),
    unless `allow_unauthenticated=True`.
  - `aclientp-bridge` (and the `ws_server_cli` bridge) gain `--token` /
    `ACP_BRIDGE_TOKEN` and `--allow-origin` for both transports; the bridge's `/status`
    needs the token too.
- `bearer_token_auth` moved to `aclientp.server_auth` (still importable from
  `aclientp.http_server`) and works with any request that has `headers`; it rejects an
  empty token.

## 0.5.0

Follows upstream `schema-v1.35.0` and `schema-v2.0.0-beta.4`.

- **Behaviour change (stricter validation):**
  - v1 `McpServer` is selected by `type`: only a missing `type` or `"stdio"` selects
    `StdioMcpServer`. Unknown transports and malformed known ones (e.g.
    `{"type": "http", "url": 42, "command": ...}`) fail validation (`-32602` on
    `session/new` and friends) instead of falling back to stdio, like the Rust SDK.
  - v1 `SetSessionConfigOptionRequest` and `InitialSessionConfigOption` reject
    `type: "boolean"` with a non-boolean `value` (upstream #2981). The models keep
    their loose shape.
  - `MessageMcpRequest` (v1 and v2): `toolCallId` requires `sessionId` (upstream #2988).
  - v2 `IdempotencyKey` must be 1 to 255 characters; other keys fail validation of
    `PromptRequest` (`-32602`), never treated as omitted.
- `MessageMcpRequest` (v1 and v2) gains optional `session_id` / `tool_call_id`, naming
  the session and tool call an `mcp/message` request was sent for (upstream #2988).
- `null` is accepted, and read as `[]`, for the initial `configOptions` of session setup
  (v1 new/load/resume/fork, v2 new/resume/fork) and for `additionalDirectories` on
  `session/options` (v1 and v2; upcoming upstream #2976).
- Requests and notifications without params leave out `params` instead of sending
  `"params": null`, which JSON-RPC does not allow (upstream #2920).
- New `aclientp.v2.idempotency`: `IdempotencyStore` with a pluggable backend
  (`InMemoryIdempotencyBackend` by default) for deduplicating `session/prompt` retries
  by `idempotencyKey`, as agents advertising `capabilities.session` must (upstream #2847).
  See "Prompt retries" in the README.
- Docs: dropped the **UNSTABLE** markers of the now stable v1 subagent, plan operation
  and state types (upstream #2939, #2898); removed the outdated "a malformed value counts
  as no controls" notes (#2891, #2946); v2 notes which `description` fields may contain
  Markdown (#2974, #2978).
- Conformance check: probes `not` and `if`/`then` constraints with payloads upstream
  rejects, compares limits behind `$ref`s and in optional constrained types, `check
  --root DIR` checks another reference directory and the report names its tag (it named
  the pinned one). The probes found a few long-standing differences, now listed in
  `conformance.toml` (v1 elicitation requests are one loose model, v1 elicitation
  property schemas have no fallback variant, the v2 `Error` model does not require
  `data` for `-32022`).
- `schema/references.toml`: the TypeScript SDK and claude-agent-acp pins moved to their
  current heads.

## 0.4.0

- **Behaviour change:** a request now returns (or raises the peer's error) only once
  the notifications received before its response have been handled, on the client and
  the agent side, for every transport. Before, the response could be delivered while
  earlier notifications (e.g. a replay's or a new session's first updates) were still
  being handled; callers had to call `wait_for_notifications()` themselves. See
  "Message ordering" in the README. A notification handler that waits for something
  only done after a later request returns now deadlocks.
- The v1 `ClientSideConnection.prompt` no longer waits separately for the turn's
  updates (the guarantee covers it).
