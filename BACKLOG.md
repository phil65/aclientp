# Backlog

Tracked findings from the package bug review that were deferred either because they break backward compatibility or because they are lower priority than the backward-compatible high-severity fixes.

---

## High Severity — Deferred (Breaking Backward Compatibility)

### 1. `ACPFileSystem.open()` overrides `open()` instead of `_open()`
- **Location:** `src/aclientp/filesystem.py:552-585`
- **Issue:** Overriding `open()` directly bypasses `fsspec.AbstractFileSystem.open()` (protocol stripping, `io.TextIOWrapper`, `compression`, `block_size`, `cache_options`). Calling `open(path, "w")` returns a binary `ACPFile` so `f.write("hello")` and `UPath.write_text(...)` raise `TypeError`; `"rt"`/`"wt"` raise `NotImplementedError`; `"ab"`/`"xb"` overwrite existing files via `pipe_file` without appending or checking existence.
- **Why deferred:** Changing `"r"`/`"w"` to return text streams breaks callers expecting binary `bytes` I/O (and existing `tests/test_filesystem.py:190`, which asserts `acp_fs.open("test.txt", "r").mode == "rb"`).
- **Planned fix:** Implement `_open()` instead of overriding `open()`, support `"ab"` (preload existing bytes) and `"xb"` (check existence first), and update `test_filesystem.py`.

### 2. Version-blind registry binary cache layout in `prepare_binary()`
- **Location:** `src/aclientp/registry/prepare.py:54-88`
- **Issue:** `prepare_binary()` caches solely at `bin_dir / binary_name` (default `~/.local/bin/<name>`), ignoring `agent.version` and `dist.archive`. Registry upgrades never replace an already-cached binary, and any unrelated binary of the same name in `~/.local/bin` shadows the registry agent.
- **Why deferred:** Changing the cache layout (e.g. keying by agent id + version or archive hash under a dedicated cache directory) changes the observable executable path and `bin_dir` contract for callers.
- **Planned fix:** Version or hash-key cached binaries (or store version metadata alongside cached installs) and refresh when the version/archive URL changes.

---

## Medium Severity

### Core RPC & Router
- **Malformed JSON-RPC objects with `"id"` resolve outgoing requests with `None`** (`src/aclientp/connection.py:410-411, 516-530`): `case {"id": _}:` routes objects lacking both `"result"` and `"error"` (or having non-string `"method"`) into `_handle_response`, resolving pending outgoing requests with `None`.
- **`DefaultMessageDispatcher` drains queued handlers during `Connection.close()`** (`src/aclientp/connection.py:167-170`, `src/aclientp/task/dispatcher.py:68-75`): `_dispatcher.stop()` runs before `_tasks.shutdown()`, so `self.supervisor.closed` is still `False` while the queue drains.
- **`RoutedAgentConnection` bypasses `strict_request_ids` on `initialize` and locks version prematurely** (`src/aclientp/router.py:68-105, 116-121`): `strict_request_ids` is enabled only after `initialize` reaches `_route`; `_route` also locks `self._target` / `protocol_version` before `initialize` succeeds (and coerces `"2"` -> `2` before v2 rejects `"2"` with `-32602`).
- **`_ensure_factory` misclassifies v1 `Agent` subclasses passed as factories as instances** (`src/aclientp/transports.py:483-494`): Missing `isinstance(agent, type)` check before `not hasattr(agent, "initialize")`.
- **`_shutdown_process` leaks `stderr_task` on `ProcessLookupError` race** (`src/aclientp/transports.py:672-690`): Uncaught `ProcessLookupError` from `process.terminate()`/`kill()` aborts `spawn_stdio_transport`'s `finally:` before cleaning up `stderr_task`.

### v2 Runtime
- **`v2.ClientSideConnection` post-`initialize` race** (`src/aclientp/v2/client.py:186-203, 222-233`): `self.initialize_response` is assigned only after `send_request("initialize", ...)` finishes awaiting `_wait_handled`, dropping post-init notifications and rejecting post-init requests with `-32600` if a pre-init notification arrived.
- **Falsy non-object `params` (`[]`, `""`, `0`, `false`) coerced to `{}`** (`src/aclientp/v2/agent.py:357, 389`, `src/aclientp/v2/client.py:193, 202`, and `src/aclientp/agent/connection.py:300, 302`): Uses `params or {}` instead of `{} if params is None else params`.

### HTTP, WebSocket & Relay
- **Unhandled `BrokenResourceError` / `ClosedResourceError` in `_deliver_raw`** (`src/aclientp/http_transport.py:160-162`): Early `reader.aclose()` can crash SSE tasks with an unhandled `ExceptionGroup`.
- **Non-object JSON `initialize` response crashes `http_transport`** (`src/aclientp/http_transport.py:373-397`): Missing `isinstance(payload, dict)` check before `_deliver(payload)`.
- **`AcpHttpServer` unhandled resource errors & permanent hang in `send_to_agent` on agent death** (`src/aclientp/http_server.py:445-453, 538-555, 696`): `_forward`/`_websocket` don't catch `ClosedResourceError`/`BrokenResourceError`, and `run()`'s `finally:` never closes `connection.to_agent` / `agent_input`.
- **`CORSMiddleware` receives un-normalized `allow_origins`** (`src/aclientp/http_server.py:386-395`): Origins with trailing `/` or mixed case pass `server_auth.origin_allowed()` but fail Starlette's `CORSMiddleware`.
- **`relay()` does not catch `BrokenPipeError` writing to stdout** (`src/aclientp/http_relay.py:58-65`, `src/aclientp/stdio.py:100-107`).
- **`ws_transport._FrameWriter.send()` crashes on invalid UTF-8** (`src/aclientp/ws_transport.py:77`): Uncaught `UnicodeDecodeError`.

### v1 Agent, Client & Helpers
- **v1 `AgentSideConnection` omits `mode="json"` in all 14 `model_dump()` calls** (`src/aclientp/agent/connection.py:149-249`).
- **v1 `_agent_handler` rejects valid requests omitting `params` for `logout` and `session/list`** (`src/aclientp/agent/connection.py:316-318, 339-341`).
- **`ACPNotifications.tool_call_progress` emits `"content": []` when `content=None`** (`src/aclientp/agent/notifications.py:180-191`), wiping existing UI content; conversely, `tool_call_update` (`L227-231`) drops explicit `content=[]`.
- **`HeadlessACPClient` terminal bugs** (`src/aclientp/client/implementations/headless_client.py:163-187, 226-231`): `terminal_output()` never populates `exit_status`; `wait_for_terminal_exit()` puts negative Unix signal codes in `uint32` `exit_code`; `cleanup()` iterates `self.terminals.items()` across an `await`.
- **`DefaultACPClient` / `HeadlessACPClient` treat `limit=0` as unlimited** (`src/aclientp/client/implementations/default_client.py:136`, `src/aclientp/client/implementations/headless_client.py:119`); `DefaultACPClient` also ignores `line`/`limit` when `use_real_files=False`.

### Filesystem
- **`ACPFile` eager-cache `AttributeError` and empty-file `AssertionError`** (`src/aclientp/filesystem.py:42-58`): `self._content = None` is set after `super().__init__()`, and `assert self._content` fails on empty files (`b""`).
- **`ACPFileSystem._makedirs` conflates `exist_ok` with `parents`, and most methods skip `_strip_protocol`** (`src/aclientp/filesystem.py:108-450`).

### Schemas & Serialization
- **Union swallowing strips extra keys** in v1 `ClientResponseMessage` / `AgentResponseMessage` / `ClientRequestMessage` (`src/aclientp/schema/messages.py:104-145`; also inverted `ClientMethod`/`AgentMethod` annotations on `L86, 142, 160, 175`), v2 `ErrorData` (`src/aclientp/schema/v2/common.py:129-149`), and v2 `MessageMcpResponse` (`src/aclientp/schema/v2/mcp.py:158-173`).
- **Schema validation / alias gaps**:
  - v2 `_multi_select_items_tag` ignores snake_case `any_of` (`src/aclientp/schema/v2/elicitation.py:149-156`).
  - v1 `InitialSessionConfigOption`, `SetSessionConfigOptionRequest`, and `SessionConfigOptionValue` diverge from `schema/v1/schema.unstable.json` (`src/aclientp/schema/config_options.py:133-190`, `src/aclientp/schema/client_requests.py:276-304`).
  - v1 `RequestPermissionOutcome` and `ToolCallContent` are undiscriminated unions with defaulted tag fields (`src/aclientp/schema/tool_call.py:340-372`).
  - v1 `UnknownStateUpdate.state` defaults to `"unknown"`, fabricating values for tagless dicts (`src/aclientp/schema/session_updates.py:640-651`).
  - v2 `SessionConfigSelectOptions` is missing `min_length=1` (`src/aclientp/schema/v2/config_options.py:60-88`).
  - v2 `RequestId = int | str` coerces booleans (`true` -> `1`) (`src/aclientp/schema/v2/common.py:86`).
- **Timezone corruption in `Annotations.optionally_create`** (`src/aclientp/schema/content_blocks.py:65-66`): Appends `"Z"` without converting timezone-aware `datetime` objects to UTC.

### Debug Server
- **`ACPDebugServer` cross-loop `await`, stdout corruption, and double-shutdown `RuntimeError`** (`src/aclientp/agent/implementations/debug_server/debug_server.py:98-128, 212-268`, `cli.py:59-64`, `mock_agent.py:91-137`): `POST /send-notification` awaits `AgentSideConnection` across event loops/threads; `uvicorn.access` and `structlog` write to `sys.stdout` (corrupting ACP stdio frames); `shutdown()` triggers a second `shutdown()` in `run()`'s `finally:`; `_run_acp_server()` never awaits `conn.wait_closed()`; `MockAgent.load_session` raises `HTTPException` and `set_session_config_option` returns `None`.

---

## Low Severity / Edge Cases

- `DebuggingMessageStateStore.resolve_outgoing` / `reject_outgoing` always log `method="unknown"` (`src/aclientp/task/debug.py:70-98`).
- `MessageSender._encode` raises `RecursionError` on cyclic payloads (`src/aclientp/task/sender.py:23-35`).
- `aclientp-bridge --port 0` binds default port `8080`/`8765` instead of an ephemeral port (`src/aclientp/bridge/__main__.py:117, 136`).
- `ACPBridge` `/status` skips `_origin_allowed` check (`src/aclientp/bridge/bridge.py:86-96`).
- `ToolCallReporter` ignores initial `status`/`raw_output` in `start()`, and `update(..., replace=True)` fails to replace `message` or clear `locations` (`src/aclientp/tool_call_reporter.py:43-90, 138-156`).
- `ACPRequests.run_command` treats `timeout_seconds=0` as no timeout and skips `fail_on_truncation` on timeout (`src/aclientp/agent/acp_requests.py:228-235`).
- `DefaultACPClient.request_permission` double-wraps `permission_outcomes` entries matching its type annotation (`src/aclientp/client/implementations/default_client.py:55, 81-83`).
- `NoOpClient.request_permission` hardcodes `option_id="allow"` instead of selecting an offered option (`src/aclientp/client/implementations/noop_client.py:49-55`).
- `IdempotencyStore` discards empty truthy-false custom backends (`src/aclientp/v2/idempotency.py:114`).
- `schema_reference._constraints` merges `anyOf`/`oneOf`/`allOf` in reversed precedence, and `reference_changes` misses commits past GitHub's 30/250 pagination limits (`src/aclientp/schema_reference.py:322-325, 1292-1307`).
- Hardcoded stale `__version__ = "0.0.1"` in `src/aclientp/__init__.py:164` (vs `0.8.0` in `pyproject.toml:5`).
- `fetch_agent` vs `list_agents` disagree on precedence for built-in agent IDs (`src/aclientp/registry/fetch.py:32-59`).
