import pytest
from litellm_adk.context.manager import ContextManager


def test_semantic_truncation_preserves_assistant_tool_action_trace():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Fetch the server status."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "function": {"name": "get_server_status", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "get_server_status", "content": "OK 200"},
        {"role": "assistant", "content": "The server is healthy."},
        {"role": "user", "content": "Now check database."},
        {"role": "assistant", "content": "Database is connected."},
        {"role": "user", "content": "Summarize everything."},
    ]

    # Truncate keeping preserve_last_n_messages=2 with budget tight enough to trigger stripping
    total_tokens = ContextManager.count_tokens(messages)
    truncated = ContextManager.semantic_truncate_history(
        messages=messages,
        max_tokens=total_tokens - 1,
        reserve_tokens=0,
        preserve_last_n_messages=2,
    )

    # In older turns, the tool output is stripped, but assistant action trace is preserved
    roles = [m["role"] for m in truncated]
    assert "system" in roles
    # Tool output was stripped from older turns
    assert "tool" not in roles
    # Check that assistant message is not lost even though content was None
    assistant_msgs = [m for m in truncated if m["role"] == "assistant"]
    assert len(assistant_msgs) >= 1
    # Check that an action description was created
    action_traces = [m["content"] for m in assistant_msgs if "[Action: Invoked" in str(m.get("content"))]
    assert len(action_traces) >= 1


def test_atomic_pairing_never_splits_tool_call_and_result():
    messages = [
        {"role": "system", "content": "System directive."},
        {"role": "user", "content": "Step 1."},
        {"role": "assistant", "content": "Doing step 1."},
        {"role": "user", "content": "Execute tool now."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_abc", "function": {"name": "do_work", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_abc", "name": "do_work", "content": "Work done successfully."},
    ]

    # Truncate with budget tight enough that it must keep either the whole tool block or drop it
    truncated = ContextManager.truncate_history(
        messages=messages,
        max_tokens=40,
    )

    # If the tool block is retained, both assistant tool_calls and tool result must exist
    tool_msgs = [m for m in truncated if m.get("role") == "tool"]
    asst_calls = [m for m in truncated if m.get("role") == "assistant" and m.get("tool_calls")]

    if tool_msgs:
        assert len(asst_calls) == len(tool_msgs)
        assert asst_calls[0]["tool_calls"][0]["id"] == tool_msgs[0]["tool_call_id"]
