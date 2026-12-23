from mcp.server.mcpserver import MCPServer

mcp = MCPServer("Calculator")


@mcp.tool()
async def add(first_num: float, second_num: float) -> dict:
    """Add two numbers and return the result."""
    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": "add",
        "result": first_num + second_num,
    }


@mcp.tool()
async def subtract(first_num: float, second_num: float) -> dict:
    """Subtract the second number from the first number."""
    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": "sub",
        "result": first_num - second_num,
    }


@mcp.tool()
async def multiply(first_num: float, second_num: float) -> dict:
    """Multiply two numbers and return the result."""
    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": "mul",
        "result": first_num * second_num,
    }


@mcp.tool()
async def divide(first_num: float, second_num: float) -> dict:
    """Divide the first number by the second number."""
    if second_num == 0:
        return {"error": "Division by zero is not allowed"}
    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": "div",
        "result": first_num / second_num,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")