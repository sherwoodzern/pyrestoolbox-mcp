"""Shared helper for the example scripts."""

from mcp import Client


async def call_tool(client: Client, name: str, arguments: dict) -> dict:
    """Call a tool and return its result dictionary, raising if the tool reports an error."""
    result = await client.call_tool(name, {"request": arguments})
    if result.is_error:
        raise RuntimeError(result.content[0].text)
    return result.structured_content
