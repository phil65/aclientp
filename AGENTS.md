# AGENTS.md

`aclientp` implements the [Agent Client Protocol](https://agentclientprotocol.com) (ACP) in typed
Python, agent and client side, for v1 and the draft v2. Architecture, usage and the upstream sync
workflow: `README.md` ("Staying in sync with upstream") and the docs in `docs/`.

## Specs

| Spec | URL | Targets | Code | Update check |
|---|---|---|---|---|
| ACP v1 | https://github.com/agentclientprotocol/agent-client-protocol/releases/tag/schema-v1.39.0 | `schema-v1.39.0` (`schema/v1/VERSION`, vendored `schema/v1/*.json`) | `src/aclientp/schema/`, `src/aclientp/agent/`, `src/aclientp/client/` | `uv run python -m aclientp.schema_reference latest` |
| ACP v2 (draft) | https://github.com/agentclientprotocol/agent-client-protocol/releases/tag/schema-v2.0.0-beta.8 | `schema-v2.0.0-beta.8` (`schema/v2/VERSION`, vendored `schema/v2/*.json`) | `src/aclientp/schema/v2/`, `src/aclientp/v2/`, `src/aclientp/router.py` | `uv run python -m aclientp.schema_reference --protocol 2 latest` |
| ACP reference implementations | https://github.com/agentclientprotocol/typescript-sdk | pinned by commit in `schema/references.toml` | `src/aclientp/router.py`, `src/aclientp/v2/`, `src/aclientp/mcp_over_acp.py`, `src/aclientp/mcp_fastmcp.py` | `uv run python -m aclientp.schema_reference refs` |
| ACP Python SDK (upstream origin, reviewed) | https://github.com/agentclientprotocol/python-sdk | pinned by commit in `schema/references.toml` (`[python-sdk]`): last reviewed `0ecac7ffea1c` (2026-12-16: #238, cleared tool collections in `contrib` snapshots, has no counterpart here), earlier reviews 2026-12-15 (five fixes since `3399c42`; #229 led to the SSE receiver-slot fix here, #227 was already handled, #232 kept as the TypeScript SDK routes it, #231 and #234 have no counterpart), 2026-12-10, 2026-12-06 and 2026-11-25 ( `~/dev/oss/ACLIENTP_UPSTREAM_REVIEW.md`) | `src/aclientp/connection.py`, `src/aclientp/task/`, `src/aclientp/stdio.py`, `src/aclientp/schema/` | `uv run python -m aclientp.schema_reference refs` |
| ACP MCP-over-ACP (RFD, unstable) | https://github.com/agentclientprotocol/agent-client-protocol/blob/main/docs/rfds/mcp-over-acp.mdx | MCP `2026-07-28`; schema models of `schema-v1.39.0` / `schema-v2.0.0-beta.8`; runtime follows the TS SDK at the `[typescript-sdk]` pin (`src/mcp/core.ts`) | `src/aclientp/mcp_over_acp.py`, `src/aclientp/mcp_fastmcp.py` (FastMCP adapter, follows `src/mcp/mcp-server.ts`), `src/aclientp/schema/mcp.py`, `src/aclientp/schema/v2/mcp.py` | `uv run python -m aclientp.schema_reference refs` (watches `src/mcp/core.ts`, `src/mcp/mcp-server.ts`); RFD history on GitHub |
| ACP Streamable HTTP & WebSocket transport (RFD, experimental) | https://agentclientprotocol.com/rfds/streamable-http-websocket-transport | unpinned (tracks latest) | `src/aclientp/http_transport.py`, `src/aclientp/http_server.py`, `src/aclientp/ws_transport.py` | https://github.com/agentclientprotocol/agent-client-protocol/blob/main/docs/rfds/streamable-http-websocket-transport.mdx |
| ACP registry | https://github.com/agentclientprotocol/registry | registry `v1` (`REGISTRY_URL` in `src/aclientp/registry/fetch.py`) | `src/aclientp/registry/` | https://github.com/agentclientprotocol/registry |
| ACP TCK (conformance suite) | https://github.com/agentclientprotocol/acp-tck | `v0.5.0` (v1 & v2 suites, stdio & Streamable HTTP) | `tests/test_acp_tck.py`, `tests/tck_agent.py` | `ACP_TCK=1 uv run pytest tests/test_acp_tck.py -v` (`duty tck`) |
