import pytest
from litellm_adk.context import ContextManager

def test_atomic_truncation_drops_tool_pair():
    """
    Ensures that when truncation occurs, it never severs an assistant tool_call
    from its corresponding tool result. Both are dropped as an atomic block.
    """
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user 1"},
        {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "test"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "tool 1 result"},
        {"role": "user", "content": "user 2"}
    ]
    
    # Force a very tight token budget so it has to drop the middle messages
    # Using 10 tokens will force it to keep only the required System prompt and the very last block
    truncated = ContextManager.truncate_history(messages, "gpt-4", max_tokens=15, reserve_tokens=0)
    
    roles = [m["role"] for m in truncated]
    
    # It should cleanly drop the middle assistant + tool pair
    assert "tool" not in roles
    assert "assistant" not in roles
    assert roles == ["system", "user"]
    assert truncated[1]["content"] == "user 2"

def test_atomic_truncation_keeps_tool_pair():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user 1"},
        {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "test"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "tool 1 result"},
        {"role": "user", "content": "user 2"}
    ]
    
    # High budget should keep everything
    truncated = ContextManager.truncate_history(messages, "gpt-4", max_tokens=1000, reserve_tokens=0)
    
    roles = [m["role"] for m in truncated]
    assert roles == ["system", "user", "assistant", "tool", "user"]


def test_context_manager_user_turn_rag_across_tool_iterations():
    from litellm_adk.context import ContextManager, ContextPolicy

    policy = ContextPolicy(context_placement="user_turn")
    cm = ContextManager(policy=policy)

    history = [
        {"role": "user", "content": "Where is my order?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": "Order #42 shipped."},
    ]
    original_user_text = history[0]["content"]

    assembled = cm.assemble_messages(
        system_prompt="You are helpful.",
        conversation_history=history,
        retrieved_documents=["Policy: Shipping takes 2 days."],
    )

    assert assembled[0]["content"] == "You are helpful."
    assert "<context>" in assembled[1]["content"]
    assert "Shipping takes 2 days." in assembled[1]["content"]
    assert assembled[1]["content"].endswith("Where is my order?")
    # Original conversation_history must not be mutated
    assert history[0]["content"] == original_user_text


def test_context_manager_user_turn_rag_multimodal_user_message():
    from litellm_adk.context import ContextManager, ContextPolicy

    cm = ContextManager(policy=ContextPolicy(context_placement="user_turn"))
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this screenshot?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "ocr", "content": "Invoice #9"},
    ]

    assembled = cm.assemble_messages(
        system_prompt="Vision helper.",
        conversation_history=history,
        retrieved_documents=["Invoice retention is 7 years."],
    )

    user_parts = assembled[1]["content"]
    assert isinstance(user_parts, list)
    assert "<context>" in user_parts[0]["text"]
    assert "What is in this screenshot?" in user_parts[0]["text"]
    # Input list dict must not be mutated
    assert history[0]["content"][0]["text"] == "What is in this screenshot?"
