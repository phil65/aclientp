"""CLI entry point for running the ACP bridge.

Usage:
    # HTTP bridge (default)
    uv run -m aclientp.bridge <command> [args...]
    uv run -m aclientp.bridge --port 8080 -- your-agent-command --arg1 value1

    # WebSocket bridge
    uv run -m aclientp.bridge --transport websocket <command> [args...]
    uv run -m aclientp.bridge -t ws --port 8765 -- uv run agentpool serve-acp
"""

import argparse
import contextlib
import logging
import os
import sys

import anyio


def main() -> None:
    """Run the ACP bridge from command line."""
    parser = argparse.ArgumentParser(
        description="Bridge a stdio ACP agent to HTTP or WebSocket transport.",
        epilog=(
            "Examples:\n"
            "  # HTTP bridge\n"
            "  acp-bridge your-agent-command\n"
            "  acp-bridge --port 8080 -- your-agent --config config.yml\n"
            "\n"
            "  # WebSocket bridge\n"
            "  acp-bridge -t ws -- uv run agentpool serve-acp\n"
            "  acp-bridge --transport websocket --port 8765 -- uv run my-agent\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("command", help="Command to spawn the ACP agent.")
    parser.add_argument("args", nargs="*", help="Arguments for the agent command.")
    parser.add_argument(
        "-t",
        "--transport",
        choices=["http", "websocket", "ws"],
        default="http",
        help="Transport type: http (default) or websocket/ws",
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=None,
        help="Port to serve on. Default: 8080 (HTTP) or 8765 (WebSocket)",
    )
    parser.add_argument(
        "-H",
        "--host",
        default="127.0.0.1",
        help="Host to bind the server to. Default: 127.0.0.1",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level. Default: INFO",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help=(
            "Browser origin allowed to connect (CORS for HTTP; other origins are refused). "
            "Can be specified multiple times."
        ),
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("ACP_BRIDGE_TOKEN"),
        help=(
            "Bearer token clients must send (Authorization: Bearer <token>). Required "
            "when binding to a non-loopback host. Default: $ACP_BRIDGE_TOKEN"
        ),
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help=(
            "HTTP: stop the agent of a client that is gone (no open stream, no request) for "
            "this long; 0: never. Default: 600"
        ),
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Working directory for the agent subprocess.",
    )

    parsed = parser.parse_args()

    if not parsed.command:
        parser.print_help()
        sys.exit(1)

    from aclientp.server_auth import InsecureServerError, check_exposure

    try:
        check_exposure(parsed.host, authenticated=bool(parsed.token), what="the ACP bridge")
    except InsecureServerError as exc:
        parser.error(f"{exc}; pass --token (or ACP_BRIDGE_TOKEN)")

    logging.basicConfig(
        level=getattr(logging, parsed.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from aclientp.environment import agent_environment

    agent_env = agent_environment(drop=["ACP_BRIDGE_TOKEN"])
    use_websocket = parsed.transport in ("websocket", "ws")

    if use_websocket:
        # Reduce websockets noise
        logging.getLogger("websockets").setLevel(logging.WARNING)

        from aclientp.bridge.ws_server import ACPWebSocketServer
        from aclientp.server_auth import bearer_token_auth

        port = 8765 if parsed.port is None else parsed.port
        server = ACPWebSocketServer(
            command=parsed.command,
            args=parsed.args,
            host=parsed.host,
            port=port,
            env=agent_env,
            inherit_defaults=False,
            cwd=parsed.cwd,
            authenticate=bearer_token_auth(parsed.token) if parsed.token else None,
            allow_origins=parsed.allow_origin,
        )

        print(f"🔗 ACP WebSocket bridge starting on ws://{parsed.host}:{port}")
        print(f"   Agent command: {parsed.command} {' '.join(parsed.args)}")

        with contextlib.suppress(KeyboardInterrupt):
            anyio.run(server.serve)
    else:
        from aclientp.bridge import ACPBridge, BridgeSettings

        port = 8080 if parsed.port is None else parsed.port
        settings = BridgeSettings(
            host=parsed.host,
            port=port,
            log_level=parsed.log_level,
            allow_origins=parsed.allow_origin if parsed.allow_origin else None,
            token=parsed.token,
            idle_timeout=parsed.idle_timeout or None,
        )

        bridge = ACPBridge(
            command=parsed.command,
            args=parsed.args,
            env=agent_env,
            inherit_defaults=False,
            cwd=parsed.cwd,
            settings=settings,
        )
        with contextlib.suppress(KeyboardInterrupt):
            anyio.run(bridge.run)


if __name__ == "__main__":
    main()
