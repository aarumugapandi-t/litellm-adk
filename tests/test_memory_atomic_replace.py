import asyncio
import pytest
from litellm_adk.memory.in_memory import InMemoryMemory
from litellm_adk.memory.conversation import ConversationMemory


@pytest.mark.asyncio
async def test_in_memory_atomic_replace():
    backend = InMemoryMemory()
    conv = ConversationMemory(backend=backend)

    # Initial history
    await conv.add_user_message("session_1", "Initial message 1")
    await conv.add_assistant_message("session_1", "Initial response 1")

    initial = await conv.get_messages("session_1")
    assert len(initial) == 2

    # Atomically replace
    new_messages = [
        {"role": "user", "content": "Updated message 1"},
        {"role": "assistant", "content": "Updated response 1"},
        {"role": "user", "content": "New turn 2"},
    ]
    await conv.replace_messages("session_1", new_messages)

    current = await conv.get_messages("session_1")
    assert len(current) == 3
    assert current[0]["content"] == "Updated message 1"
    assert current[2]["content"] == "New turn 2"


@pytest.mark.asyncio
async def test_concurrent_message_operations():
    backend = InMemoryMemory()
    conv = ConversationMemory(backend=backend)

    # Concurrently add messages from multiple tasks
    async def _writer(idx: int):
        await conv.add_user_message("session_concurrent", f"Message {idx}")

    tasks = [_writer(i) for i in range(20)]
    await asyncio.gather(*tasks)

    messages = await conv.get_messages("session_concurrent")
    assert len(messages) == 20
