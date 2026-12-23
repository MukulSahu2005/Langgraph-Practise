# import asyncio
# import os
# from dotenv import load_dotenv
# from fastmcp import Client
# from langchain.mcp import MCPAdapter
# from fastmcp.client.transports import StreamableHttpTransport

# load_dotenv()


# async def main():
#   token = os.getenv("GITHUB_TOKEN")
  
# #   client = Client(
# #     "https://api.githubcopilot.com/mcp/readonly",
# #     auth=token
# #   )

# #   async with MCPAdapter(client) as adapter:
# #     github_tools = await adapter.list_tools()
    
# #     print("\nGitHub MCP tools:\n")
# #     for tool in github_tools:
# #       print(tool.name)


#   transport = StreamableHttpTransport(
#     "https://api.githubcopilot.com/mcp/readonly",
#     headers={
#       "Authorization": f"Bearer {token}",
#        "X-MCP-Toolsets": "repos,issues,pull_requests"
#     }
#   )

#   client = Client(transport)

#   async with client:
#       tools = await client.list_tools()

#       for tool in tools:
#           print(tool.name)

# if __name__ == "__main__":
#   asyncio.run(main())


import asyncio
import os
from dotenv import load_dotenv
from langchain.mcp import MCPAdapter

load_dotenv()

mcp_config = {
  "github": {
    "transport": "streamable-http",
    "url": "https://api.githubcopilot.com/mcp/readonly",
    "headers": {
      "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}",
      "X-MCP-Toolsets": "repos,issues,pull_requests",
    },
  }
}

async def main():
  async with MCPAdapter(mcp_config) as adapter:
    tools = await adapter.list_tools()

    print("\nGitHub MCP tools:\n")

    for tool in tools:
      print(tool.name)

if __name__ == "__main__":
  asyncio.run(main())