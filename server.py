#!/usr/bin/env python3
"""Entry point for pyResToolbox MCP server.

Run with:
    python server.py

Or for HTTP:
    python server.py --transport http --port 8000
"""

from pyrestoolbox_mcp import mcp  # noqa: F401
from pyrestoolbox_mcp.__main__ import main

if __name__ == "__main__":
    main()
