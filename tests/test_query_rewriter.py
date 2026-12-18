import pytest
from litellm_adk.memory.query_rewriter import ContextualQueryRewriter
from litellm_adk.memory.extractor import MemoryExtractor
from litellm_adk.memory.long_term import LongTermMemory


def test_is_anaphoric_or_brief():
    assert ContextualQueryRewriter.is_anaphoric_or_brief("Yes") is True
    assert ContextualQueryRewriter.is_anaphoric_or_brief("proceed with option 2") is True
    assert ContextualQueryRewriter.is_anaphoric_or_brief("What about that?") is True
    assert (
        ContextualQueryRewriter.is_anaphoric_or_brief(
            "How do I configure the postgresql connection pool size in production environment?"
        )
        is False
    )


@pytest.mark.asyncio
async def test_contextual_query_rewriting_heuristic():
    history = [
        {"role": "user", "content": "We need to deploy PostgreSQL with pgvector enabled."},
        {"role": "assistant", "content": "I can help configure the PostgreSQL database with vector extensions."},
    ]

    query = "Proceed with that"
    rewritten = await ContextualQueryRewriter.rewrite_query(query, conversation_history=history)
    assert "Proceed with that" in rewritten
    # Contextual keywords should be fused in
    assert any(w in rewritten.lower() for w in ["postgresql", "pgvector", "database", "vector"])


@pytest.mark.asyncio
async def test_memory_extractor_heuristic():
    mem = LongTermMemory()
    extractor = MemoryExtractor(memory=mem)

    user_turn = "I always prefer using pytest over unittest for async python code."
    extracted = await extractor.extract_from_turn(
        user_id="dev_user",
        user_prompt=user_turn,
        assistant_response="Understood, I will format all tests with pytest.",
    )

    assert len(extracted) >= 1
    # Check that episodic memory was stored
    facts = await mem.retrieve_user_context(user_id="dev_user", query="pytest")
    assert any("pytest" in f.lower() for f in facts)
