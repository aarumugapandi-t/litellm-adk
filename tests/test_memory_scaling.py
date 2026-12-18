"""Comprehensive tests for Cognitive Long-Term Memory Scaling:
- Token-bounded user profiles with pinned keys and relevance gating
- Tri-factor episodic scoring with exponential recency decay and salience
- Memory access reinforcement
- SaveMemoryTool model-driven extraction
- MemoryConsolidator deduplication and stale memory archiving
"""

import time
import pytest
from typing import Dict, Any

from litellm_adk.memory import (
    LongTermMemory,
    MemoryPolicy,
    ProfilePolicy,
    MemoryConsolidator,
    SaveMemoryTool,
    create_save_memory_tool,
)
from litellm_adk.vector import InMemoryVectorStore
from litellm_adk.agent import Agent


@pytest.mark.asyncio
async def test_profile_token_budget_enforcement():
    """Verify that when a user has many profile attributes, total tokens stay strictly within max_profile_tokens."""
    policy = ProfilePolicy(
        max_profile_tokens=40,
        always_include_keys={"role", "response_format"},
    )
    ltm = LongTermMemory(profile_policy=policy)

    # Add pinned attributes
    await ltm.add_profile_attribute("alice", "role", "Staff Systems Architect")
    await ltm.add_profile_attribute("alice", "response_format", "concise bullet points")

    # Add 15 unpinned attributes
    for i in range(15):
        await ltm.add_profile_attribute("alice", f"preference_{i}", f"detailed configuration preference description value number {i}")

    profile = await ltm.get_profile("alice")

    # Pinned keys must be present
    assert "role" in profile
    assert "response_format" in profile
    assert profile["role"] == "Staff Systems Architect"

    # Total estimated tokens must not exceed budget
    total_tokens = sum(max(1, len(f"{k}: {v}") // 4) for k, v in profile.items())
    assert total_tokens <= policy.max_profile_tokens

    # Verify context assembly also respects the budget
    context = await ltm.retrieve_user_context("alice")
    assert any("role: Staff Systems Architect" in line for line in context)
    assert any("response_format: concise bullet points" in line for line in context)
    assert len(context) < 17  # Much fewer than the 17 total attributes added


@pytest.mark.asyncio
async def test_profile_relevance_gating_on_query():
    """Verify that when profile attributes exceed token budget, query relevance gates which attributes are loaded."""
    policy = ProfilePolicy(
        max_profile_tokens=22,
        always_include_keys={"role"},
        gating_strategy="keyword",
    )
    ltm = LongTermMemory(profile_policy=policy)

    await ltm.add_profile_attribute("bob", "role", "Lead Engineer")
    await ltm.add_profile_attribute("bob", "database_engine", "PostgreSQL 16 with pgvector extension")
    await ltm.add_profile_attribute("bob", "frontend_framework", "React 19 with Tailwind and NextJS App Router")
    await ltm.add_profile_attribute("bob", "k8s_cluster", "Amazon EKS with Karpenter autoscaling")

    # Query specifically about database
    db_profile = await ltm.get_profile("bob", query="What indexing strategy should we use for postgresql database tables?")
    assert "role" in db_profile
    assert "database_engine" in db_profile
    assert "frontend_framework" not in db_profile

    # Query specifically about frontend
    ui_profile = await ltm.get_profile("bob", query="How to configure React Tailwind styles?")
    assert "role" in ui_profile
    assert "frontend_framework" in ui_profile
    assert "database_engine" not in ui_profile


@pytest.mark.asyncio
async def test_episodic_tri_factor_scoring_and_recency_decay():
    """Verify tri-factor composite scoring prioritizes recent memories over stale memories with equal similarity."""
    vstore = InMemoryVectorStore()
    policy = MemoryPolicy(
        similarity_weight=0.4,
        recency_weight=0.5,
        salience_weight=0.1,
        decay_rate_per_hour=0.01,
    )
    ltm = LongTermMemory(episodic_store=vstore, episodic_policy=policy)

    now = time.time()
    one_month_ago = now - (86400 * 30)

    # 1. Add stale memory from 30 days ago
    await ltm.add_episodic_memory(
        user_id="charlie",
        content="Primary database backend is MySQL 5.7 running on Aurora.",
        metadata={"created_at": one_month_ago, "last_accessed_at": one_month_ago},
        salience=6.0,
    )

    # 2. Add recent memory from right now
    await ltm.add_episodic_memory(
        user_id="charlie",
        content="Primary database backend was migrated to PostgreSQL 16 on RDS.",
        metadata={"created_at": now, "last_accessed_at": now},
        salience=6.0,
    )

    results = await ltm.search_episodic_memory("charlie", "What primary database backend is used?", limit=2)
    assert len(results) == 2
    # The recent PostgreSQL memory must be ranked first due to recency decay on MySQL
    assert "PostgreSQL" in results[0]
    assert "MySQL" in results[1]


@pytest.mark.asyncio
async def test_episodic_access_reinforcement():
    """Verify that recalling a memory reinforces its last_accessed_at timestamp and access_count."""
    vstore = InMemoryVectorStore()
    policy = MemoryPolicy(auto_reinforce=True)
    ltm = LongTermMemory(episodic_store=vstore, episodic_policy=policy)

    now = time.time()
    two_days_ago = now - (86400 * 2)

    await ltm.add_episodic_memory(
        user_id="dave",
        content="All cloud workloads require AWS IAM Identity Center authentication.",
        metadata={"created_at": two_days_ago, "last_accessed_at": two_days_ago, "access_count": 1},
    )

    # Verify initial state in vector item metadata
    item = list(vstore._items.values())[0]
    assert item.metadata["access_count"] == 1
    assert item.metadata["last_accessed_at"] == two_days_ago

    # Perform search to trigger auto-reinforcement
    results = await ltm.search_episodic_memory("dave", "IAM Identity Center authentication", limit=1)
    assert len(results) == 1

    # Verified metadata was refreshed
    assert item.metadata["access_count"] == 2
    assert item.metadata["last_accessed_at"] >= now


@pytest.mark.asyncio
async def test_save_memory_tool_execution():
    """Verify SaveMemoryTool correctly records declarative profile attributes and episodic facts."""
    ltm = LongTermMemory()
    tool = create_save_memory_tool(ltm)

    # 1. Save profile attribute
    res1 = await tool.execute(
        fact="Never use tabs, use 4 spaces for indentation.",
        category="code_formatting",
        salience=9,
        is_profile_attribute=True,
        key="indentation_rule",
        user_id="eve",
    )
    assert "Saved profile attribute 'indentation_rule'" in res1

    profile = await ltm.get_profile("eve")
    assert profile.get("indentation_rule") == "Never use tabs, use 4 spaces for indentation."

    # 2. Save episodic memory chunk
    vstore = InMemoryVectorStore()
    ltm.episodic_store = vstore
    res2 = await tool.execute(
        fact="User decided to deprecate REST API v1 in Q4.",
        category="roadmap",
        salience=7,
        is_profile_attribute=False,
        user_id="eve",
    )
    assert "Stored episodic memory chunk" in res2

    episodic_items = list(vstore._items.values())
    assert len(episodic_items) == 1
    assert "deprecate REST API v1" in episodic_items[0].text
    assert episodic_items[0].metadata["salience_score"] == 7.0
    assert episodic_items[0].metadata["category"] == "roadmap"


@pytest.mark.asyncio
async def test_memory_consolidator_deduplication_and_archiving():
    """Verify MemoryConsolidator deduplicates profile keys and archives stale, low-access episodic records."""
    vstore = InMemoryVectorStore()
    ltm = LongTermMemory(episodic_store=vstore)
    consolidator = MemoryConsolidator(ltm)

    # Setup redundant profile keys with different casing/whitespace
    await ltm.add_profile_attribute("frank", "tone", "formal", priority=1)
    await ltm.add_profile_attribute("frank", "Tone ", "strictly concise bullet points", priority=5)

    # Setup 1 active episodic memory and 1 stale memory (45 days old, access_count=1)
    now = time.time()
    forty_five_days_ago = now - (86400 * 45)

    await ltm.add_episodic_memory(
        user_id="frank",
        content="Temporary debugging session note from last month.",
        metadata={"created_at": forty_five_days_ago, "last_accessed_at": forty_five_days_ago, "access_count": 1},
    )
    await ltm.add_episodic_memory(
        user_id="frank",
        content="Current active production architectural decision: use Redis cluster.",
        metadata={"created_at": now, "last_accessed_at": now, "access_count": 5},
    )

    # Run consolidation
    summary = await consolidator.consolidate_memories("frank", archive_stale_days=30)
    assert summary["status"] == "success"
    assert summary["profile_deduplication"]["deduplicated_count"] == 1
    assert summary["archived_episodic_count"] == 1

    # Profile should keep the higher-priority winner
    profile = await ltm.get_profile("frank")
    assert len(profile) == 1
    assert profile.get("Tone ") == "strictly concise bullet points"

    # Search should exclude archived memories by default
    active_memories = await ltm.search_episodic_memory("frank", "session note or redis cluster", limit=5)
    assert any("Redis cluster" in m for m in active_memories)
    assert not any("Temporary debugging" in m for m in active_memories)


@pytest.mark.asyncio
async def test_agent_consolidate_memory_integration():
    """Verify Agent.consolidate_memory invokes the consolidator smoothly."""
    vstore = InMemoryVectorStore()
    ltm = LongTermMemory(episodic_store=vstore)
    agent = Agent(model="gpt-4o", api_key="sk-test", long_term_memory=ltm)

    await ltm.add_profile_attribute("grace", "env", "production")
    result = await agent.consolidate_memory(user_id="grace")
    assert result["status"] == "success"
    assert result["user_id"] == "grace"


# ---------------------------------------------------------------------------
# New tests: Dynamic retrieval architecture
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pinned_profile_excludes_unpinned_candidates():
    """get_pinned_profile() must return ONLY always_include_keys attributes
    regardless of how many other attributes exist in the profile."""
    from litellm_adk.memory import ProfilePolicy

    policy = ProfilePolicy(
        max_profile_tokens=500,
        always_include_keys={"role", "security_level"},
    )
    ltm = LongTermMemory(profile_policy=policy)
    uid = "test_user_pinned"

    # Add pinned attributes
    await ltm.add_profile_attribute(uid, "role", "senior engineer")
    await ltm.add_profile_attribute(uid, "security_level", "admin")
    # Add many unpinned attributes that should be excluded
    for i in range(10):
        await ltm.add_profile_attribute(uid, f"pref_{i}", f"value_{i}")

    pinned = await ltm.get_pinned_profile(user_id=uid)

    assert "role" in pinned
    assert "security_level" in pinned
    # None of the unpinned candidate attributes should be present
    for i in range(10):
        assert f"pref_{i}" not in pinned, f"pref_{i} should not be in pinned profile"


@pytest.mark.asyncio
async def test_recall_memory_tool_retrieves_episodic_content():
    """RecallMemoryTool must call search_episodic_memory and return formatted entries."""
    from litellm_adk.memory import RecallMemoryTool
    from litellm_adk.session.session import current_user_id

    vstore = InMemoryVectorStore()
    ltm = LongTermMemory(episodic_store=vstore)
    uid = "recall_user"

    # Populate episodic memory with known content
    await ltm.add_episodic_memory(uid, "The team decided to use PostgreSQL for OLTP workloads.", salience=8.0)
    await ltm.add_episodic_memory(uid, "Rate limiting was set to 1000 req/min per API key.", salience=7.0)

    tool = RecallMemoryTool(memory=ltm)

    # Execute the inner function by calling the tool's underlying async fn
    token = current_user_id.set(uid)
    try:
        result = await tool.func(query="database decision", limit=5)
    finally:
        current_user_id.reset(token)

    # Should return a non-empty result containing the episodic content
    assert "No relevant" not in result
    assert "Recalled episodic memories:" in result
    assert "PostgreSQL" in result


@pytest.mark.asyncio
async def test_dynamic_mode_only_injects_pinned_profile():
    """In dynamic retrieval mode, Agent.run() must only pass pinned profile
    attributes as long_term_memories — episodic content must NOT be pre-injected."""
    from litellm_adk.memory import ProfilePolicy
    from litellm_adk.context.policy import ContextPolicy
    from litellm_adk.context.manager import ContextManager
    from unittest.mock import AsyncMock, MagicMock, patch

    policy = ProfilePolicy(
        max_profile_tokens=500,
        always_include_keys={"role"},
    )
    vstore = InMemoryVectorStore()
    ltm = LongTermMemory(profile_policy=policy, episodic_store=vstore)
    uid = "dynamic_user"

    # Pinned attribute
    await ltm.add_profile_attribute(uid, "role", "architect")
    # Unpinned attribute — must NOT appear in static injection under dynamic mode
    await ltm.add_profile_attribute(uid, "coding_style", "functional")
    # Episodic entry — must NOT appear in static injection under dynamic mode
    await ltm.add_episodic_memory(uid, "Past decision: chose Kafka over RabbitMQ.", salience=9.0)

    ctx_policy = ContextPolicy(memory_retrieval_mode="dynamic")
    ctx_manager = ContextManager(policy=ctx_policy)

    agent = Agent(
        model="gpt-4o",
        api_key="sk-test",
        long_term_memory=ltm,
        context_manager=ctx_manager,
    )

    captured_memories: list = []

    async def mock_loop_run(*args, **kwargs):
        captured_memories.extend(kwargs.get("long_term_memories") or [])
        # Return a minimal AgentResult-like object
        from litellm_adk.agent.result import AgentResult
        from litellm_adk.models.base import ModelUsage
        return AgentResult(
            text="ok",
            run_id="r1",
            session_id="s1",
            usage=ModelUsage(),
            tool_calls=[],
        )

    with patch.object(agent.loop, "run", side_effect=mock_loop_run):
        with patch.object(
            agent.conversation_memory, "get_messages", new_callable=AsyncMock, return_value=[]
        ):
            with patch.object(
                agent.conversation_memory.backend, "clear", new_callable=AsyncMock
            ):
                with patch.object(
                    agent.conversation_memory.backend, "add_messages", new_callable=AsyncMock
                ):
                    await agent.run("What database should I use?", user_id=uid)

    # Only the pinned "role" key should appear
    pinned_entries = [m for m in captured_memories if "role" in m]
    unpinned_entries = [m for m in captured_memories if "coding_style" in m]
    episodic_entries = [m for m in captured_memories if "Kafka" in m]

    assert len(pinned_entries) >= 1, "Pinned 'role' attribute must be present"
    assert len(unpinned_entries) == 0, "Unpinned 'coding_style' must NOT be pre-injected in dynamic mode"
    assert len(episodic_entries) == 0, "Episodic memories must NOT be pre-injected in dynamic mode"


@pytest.mark.asyncio
async def test_semantic_preference_store_retrieval():
    """Verify that when preference_store is configured, non-pinned preferences
    are indexed as embeddings and retrieved contextually based on the user query."""
    pref_store = InMemoryVectorStore()
    policy = ProfilePolicy(
        max_profile_tokens=200,
        always_include_keys={"role"},
    )
    ltm = LongTermMemory(preference_store=pref_store, profile_policy=policy)
    uid = "semantic_pref_user"

    # Pinned attribute
    await ltm.add_profile_attribute(uid, "role", "Staff Architect")
    # Non-pinned attributes that get embedded into preference_store
    await ltm.add_profile_attribute(uid, "preferred_db", "PostgreSQL RDS")
    await ltm.add_profile_attribute(uid, "frontend_framework", "React and Tailwind")
    await ltm.add_profile_attribute(uid, "timezone", "UTC+0")

    # Query specifically about database architecture
    profile = await ltm.get_profile(user_id=uid, query="What database should we deploy?")

    # Pinned key must always be present
    assert "role" in profile
    # Database preference should be retrieved via semantic search
    assert "preferred_db" in profile
    # Timezone or frontend should not pollute if budget or relevance ranks database higher
    assert profile["preferred_db"] == "PostgreSQL RDS"
