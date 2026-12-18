"""Model Context Protocol (MCP) Integration Example.
Demonstrates connecting a LiteLLM ADK Agent to an authenticated remote Streamable HTTP
MCP server (INDmoney at https://mcp.indmoney.com/mcp) using OAuth 2.1 PKCE, dynamically
discovering its tools, and invoking them inside an agent reasoning loop.

Supported transports:
- Streamable HTTP Transport (`transport="http"`, e.g., remote `/mcp` endpoints with OAuth 2.1 / Bearer auth)
- SSE Transport (`transport="sse"`, e.g., legacy remote `/sse` endpoints)
- Stdio Transport (`transport="stdio"`, e.g., `node dist/index.js` or `npx` servers)

Prerequisites:
    Set your LLM configuration (or adjust defaults below):
      $env:LITELLM_MODEL="command-a-03-2025"
      $env:LITELLM_BASE_URL="http://localhost:4000/v1"
      $env:LITELLM_API_KEY="sk-1234"

Run:
    python examples/mcp_agent.py
"""

import asyncio
import os

from litellm_adk import Agent


async def run_indmoney_mcp_agent(
    user_query: str = "Summarize my current INDmoney portfolio holdings and overall asset allocation.",
) -> None:
    """Connects to the INDmoney Streamable HTTP MCP server via OAuth 2.1 and runs an Agent."""
    agent = Agent(
        name="indmoney_portfolio_agent",
        model=os.getenv("LITELLM_MODEL", "command-a-03-2025"),
        base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1"),
        api_key=os.getenv("LITELLM_API_KEY", "sk-1234"),
        system_prompt=(
            "You are a financial portfolio assistant with read-only access to the user's "
            "INDmoney account via the Model Context Protocol (MCP). Use the discovered MCP "
            "tools to ground every answer in live portfolio data."
        ),
        mcp_servers=[
            # 1. Authenticated Remote Streamable HTTP MCP Server (INDmoney with OAuth 2.1 PKCE)
            # On first run, your browser opens to complete INDmoney login; tokens are cached
            # under ~/.litellm_adk/mcp_oauth/ for subsequent runs.
            {
                "name": "indmoney",
                "transport": "http",
                "url": "https://mcp.indmoney.com/mcp",
                "auth_type": "oauth2",
                "oauth_token_storage": "file",
                "oauth_open_browser": True,
            },
            # 2. Local Stdio MCP Server (reference)
            # {
            #     "transport": "stdio",
            #     "command": "node",
            #     "args": [r"dist\index.js"],
            #     "cwd": r"D:\KiBO\mcp\web-search-mcp",
            # },
            # 3. Remote SSE MCP Server with Bearer Token (reference)
            # {
            #     "transport": "sse",
            #     "url": "https://mcp.company.internal/sse",
            #     "token": "your_bearer_token",
            # },
        ],
    )

    print(f"\nUser Query: {user_query}\n")
    print("Connecting to INDmoney MCP server and running agent reasoning loop...")

    try:
        async with agent:
            print(f"Discovered {len(agent.tools)} MCP tool(s).")
            result = await agent.ainvoke(user_query)

            print("\nAgent Response:")
            print(result.text)

            if result.tool_calls:
                print("\nExecuted MCP Tool Calls:")
                for call in result.tool_calls:
                    print(f"  - Tool: {call.tool_name}")
                    print(f"    Arguments: {call.arguments}")
                    result_preview = str(call.result)[:200]
                    print(f"    Result Preview: {result_preview}...")

            print(f"\nExecution stats: {result.duration:.2f}s, {result.usage.total_tokens} tokens")

    except Exception as exc:
        print(f"\nAgent execution encountered an error: {exc}")
        print(
            "\nNote: Ensure your LLM endpoint (LITELLM_BASE_URL / LITELLM_API_KEY) is reachable "
            "and complete the INDmoney OAuth login in the opened browser window."
        )
    agent.aclose()


if __name__ == "__main__":
    asyncio.run(run_indmoney_mcp_agent())


