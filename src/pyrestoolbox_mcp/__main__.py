"""Command line entry point: python -m pyrestoolbox_mcp [--transport http --port 8000] [--debug]."""

import argparse
import logging

from .server import mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="pyResToolbox MCP server")
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="http and sse only")
    parser.add_argument("--port", type=int, default=8000, help="http and sse only")
    parser.add_argument("--debug", action="store_true", help="log calculation details to stderr")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger("pyrestoolbox_mcp").setLevel(logging.DEBUG)

    if args.transport == "stdio":
        mcp.run()
    else:
        transport = "streamable-http" if args.transport == "http" else "sse"
        mcp.run(transport=transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
