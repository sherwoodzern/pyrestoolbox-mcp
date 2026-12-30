"""MCPServer subclass used by the pyResToolbox server."""

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError


class ReservoirServer(MCPServer):
    """MCPServer that tells the client why a calculation failed.

    MCPServer replaces the text of any exception other than ToolError with
    "Error executing tool <name>". pyResToolbox reports bad inputs as ValueError and
    similar, and the caller needs that text to correct the request.
    """

    async def call_tool(self, name: str, arguments: dict[str, Any], context=None):
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError as exc:
            raise ToolError(f"Error calling tool '{name}': {exc.__cause__}") from exc
