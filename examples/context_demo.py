import asyncio
import os
from litellm_adk import LiteLLMAgent, tool
from litellm_adk.context import ContextManager, ContextPolicy, ContextStrategy


async def main():
    # 1. Setup small context limit (e.g. 400 tokens) to force truncation while keeping system prompt cache-friendly
    @tool
    def get_weather(city: str):
        """Get weather info."""
        return f"The weather in {city} is sunny."

    context_mgr = ContextManager(
        policy=ContextPolicy(
            max_tokens=400,
            strategy=ContextStrategy.SLIDING_WINDOW,
            preserve_system_prompt=True,
            preserve_last_n_messages=2,
            context_placement="user_turn",
        )
    )

    agent = LiteLLMAgent(
        model=os.getenv("LITELLM_MODEL", "command-a-03-2025"),
        api_key=os.getenv("LITELLM_API_KEY", "sk-1234"),
        base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1"),
        context_manager=context_mgr,
        system_prompt="You are a helpful assistant. Keep your answers brief.",
        tools=[get_weather],
    )

    try:
        session_id = "truncation-test"
        print(f"--- 🧱 Context Truncation Demo (Limit: 400 Tokens) ---")

        # Turn 1: Save a secret
        print("\n[Turn 1] User: My favorite color is 'Indigo'.")
        await agent.ainvoke("My favorite color is 'Indigo'.", session_id=session_id)

        # Turn 2: Noise to fill context
        print("[Turn 2] User: What is the weather in NYC?")
        await agent.ainvoke("What is the weather in NYC?", session_id=session_id)

        # Turn 3: Large text to push Turn 1 out of the window
        noise = "The quick brown fox jumps over the lazy dog. " * 15
        print(f"[Turn 3] User: (Sending 300+ tokens of noise...)")
        await agent.ainvoke(f"Just summarize this briefly: {noise}", session_id=session_id)

        # Turn 4: Final verification
        print("\n[Turn 4] User: What was my favorite color from Turn 1?")
        response = await agent.ainvoke("What was my favorite color from Turn 1?", session_id=session_id)
        print(f"Agent: {response}")
        print("\n(Note: If Turn 1 were truncated, the agent might say it doesn't know.)")

    finally:
        await agent.aclose()

if __name__ == "__main__":
    asyncio.run(main())
