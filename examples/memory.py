"""Example demonstrating session-isolated conversation memory with LiteLLM ADK."""

import asyncio
import os
from litellm_adk import Agent, InMemoryMemory


async def main():
    agent = Agent(
        model=os.getenv("LITELLM_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("LITELLM_API_KEY", os.getenv("OPENAI_API_KEY")),
        base_url=os.getenv("LITELLM_BASE_URL"),
        memory=InMemoryMemory(),
        system_prompt="You are a concise, helpful assistant.",
    )

    session_id = "demo-session-1"

    print("[Turn 1] Remembering user context within a session...")
    r1 = await agent.run(
        "I'm working on a Rust CLI tool named CargoWatch.",
        session_id=session_id,
    )
    print(f"Response: {r1.text}\n")

    print("[Turn 2] Continuing within the same session...")
    r2 = await agent.run(
        "What language and project name did I just mention?",
        session_id=session_id,
    )
    print(f"Response: {r2.text}\n")

    print("[Turn 3] Isolated new session...")
    r3 = await agent.run(
        "Do you know what project I am working on?",
        session_id="demo-session-2",
    )
    print(f"Response: {r3.text}")


if __name__ == "__main__":
    asyncio.run(main())
