"""Behaviour that must survive the move from FastMCP to MCPServer."""


async def test_every_tool_has_structured_output(mcp_client):
    tools = (await mcp_client.list_tools()).tools
    assert [t.name for t in tools if t.output_schema is None] == []


async def test_failed_calculation_explains_itself(mcp_client):
    result = await mcp_client.call_tool(
        "validate_gas_gravities",
        {"request": {"rsp": 700.0, "rst": 100.0, "sg_st": 1.2}},
    )
    assert result.is_error
    assert "must be positive" in result.content[0].text
