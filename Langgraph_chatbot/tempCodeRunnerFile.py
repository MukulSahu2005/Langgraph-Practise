
#     {
#         "arith": {
#             "transport": "stdio",
#             "command": sys.executable,
#             "args": [r"E:\Coding VS\LangGraph Practise\Langgraph_chatbot\Math MCP Server\main.py"],
#         },
#         "github": {
#             "transport": "streamable-http",
#             "url": "https://api.githubcopilot.com/mcp/readonly",
#             "headers": {
#                 "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}",
#                 "X-MCP-Toolsets": "repos,issues,pull_requests",
#             },
#         }
        
#     }
# )
