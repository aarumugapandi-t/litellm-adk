"""Enterprise Cognitive Memory Architecture with Embedding-Based Retrieval.

Demonstrates:
1. Embedding Model Setup: LiteLLMEmbedder configured through LiteLLM Gateway.
2. Knowledge Base (RAG): Chunks indexed and retrieved via vector embeddings.
3. Semantic User Preferences (Tier 2): Unpinned preferences embedded and surfaced
   strictly by semantic similarity to the query, avoiding system prompt bloat.
4. Episodic Long-Term Memory (Tier 3): Past decisions embedded and retrieved
   via composite scoring (similarity + recency decay + salience).
5. Dynamic System Prompt: Only pinned core constraints (Tier 1) enter the system
   prompt; all context and history remain in conversation turns or tool calls.
"""

import asyncio
import os
import sys

# Ensure clean console output on all terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from litellm_adk import Agent
from litellm_adk.context import ContextManager, ContextPolicy, ContextStrategy
from litellm_adk.memory import (
    InMemoryMemory,
    LongTermMemory,
    MemoryPolicy,
    ProfilePolicy,
    create_recall_memory_tool,
    create_save_memory_tool,
)
from litellm_adk.vector import InMemoryVectorStore, LiteLLMEmbedder, Retriever


async def main():
    print("=" * 75)
    print("  LiteLLM ADK: Cognitive Memory with Embedding-Based Chunk Retrieval")
    print("=" * 75)

    # -----------------------------------------------------------------------
    # 1. Gateway & Embedding Model Configuration
    # -----------------------------------------------------------------------
    model_name = os.getenv("LITELLM_MODEL", "openai/command-a-03-2025")
    base_url = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    api_key = os.getenv("LITELLM_API_KEY", "sk-1234")
    embedding_model = os.getenv("LITELLM_EMBEDDING_MODEL", "gemini-embedding-001")

    print(f"LLM Model:        {model_name}")
    print(f"Embedding Model:  {embedding_model}")
    print(f"Gateway URL:      {base_url}")
    print("-" * 75)

    # Real embedding model routed through LiteLLM Gateway
    embedder = LiteLLMEmbedder(
        model=embedding_model,
        api_key=api_key,
        base_url=base_url,
    )

    # -----------------------------------------------------------------------
    # 2. Knowledge Base (RAG): Chunks Indexed with Vector Embeddings
    # -----------------------------------------------------------------------
    print("\n[Step 1] Indexing Knowledge Base chunks with vector embeddings...")
    rag_store = InMemoryVectorStore(embedder=embedder)
    retriever = Retriever(vector_store=rag_store, embedder=embedder, top_k=2, similarity_threshold=0.75)

    knowledge_chunks = [
        "Corporate Travel Policy: Flights exceeding 6 hours are eligible for Business Class.",
        "Incident Escalation Matrix: Critical P0 security incidents require notifying the CISO within 15 minutes.",
        "Data Retention Standard: Customer telemetry logs must be encrypted with AES-256 and purged after 90 days.",
    ]
    await retriever.add_documents(knowledge_chunks)
    print(f"Indexed {len(knowledge_chunks)} policy chunks with {embedding_model} embeddings.")

    # -----------------------------------------------------------------------
    # 3. Three-Tier Cognitive Memory with Embedding-Based Preference Store
    # -----------------------------------------------------------------------
    print("\n[Step 2] Initializing Three-Tier Long-Term Memory...")

    # Tier 1: Pinned Profile Policy (Strict token budget in system prompt)
    profile_policy = ProfilePolicy(
        max_profile_tokens=150,
        always_include_keys={"role", "response_format"},
    )

    # Tier 2: Semantic Preference Store (Embeddings-based, per user)
    preference_store = InMemoryVectorStore(embedder=embedder)

    # Tier 3: Episodic Store (Embeddings-based, historical context)
    episodic_store = InMemoryVectorStore(embedder=embedder)

    episodic_policy = MemoryPolicy(
        similarity_weight=0.5,
        recency_weight=0.3,
        salience_weight=0.2,
        decay_rate_per_hour=0.01,
        auto_reinforce=True,
    )

    long_term_mem = LongTermMemory(
        preference_store=preference_store,
        episodic_store=episodic_store,
        profile_policy=profile_policy,
        episodic_policy=episodic_policy,
    )

    # Pre-seed user preferences:
    user_id = "alice_sec_ops"
    # Pinned keys -> enter system prompt (Tier 1)
    await long_term_mem.add_profile_attribute(user_id, "role", "Lead Infrastructure Architect")
    await long_term_mem.add_profile_attribute(user_id, "response_format", "concise bullet points")

    # Non-pinned keys -> indexed as embeddings in preference_store (Tier 2)
    await long_term_mem.add_profile_attribute(user_id, "preferred_db", "PostgreSQL RDS in us-east-1")
    await long_term_mem.add_profile_attribute(user_id, "coding_language", "Python with type hints")
    await long_term_mem.add_profile_attribute(user_id, "timezone", "UTC")

    # Pre-seed episodic memories -> indexed as embeddings in episodic_store (Tier 3)
    await long_term_mem.add_episodic_memory(
        user_id=user_id,
        content="Incident 2025-Q3: Auth outage resolved by automated JWT signing key rotation every 30 days.",
        salience=8.0,
    )
    await long_term_mem.add_episodic_memory(
        user_id=user_id,
        content="Architecture Decision: All database traffic must be routed through AWS PrivateLink.",
        salience=7.0,
    )

    # -----------------------------------------------------------------------
    # 4. Demonstrate Embedding-Based Chunk Retrieval Directly
    # -----------------------------------------------------------------------
    print("\n[Step 3] Demonstrating embedding-based chunk retrieval:")

    # 4a. RAG Knowledge Search
    rag_query = "What is the policy for P0 security incidents?"
    try:
        rag_results = await retriever.retrieve(rag_query, top_k=1)
        print(f"\n  Query: '{rag_query}'")
        for r in rag_results:
            print(f"  -> RAG Chunk: '{r.text}' (Cosine Similarity: {r.score:.4f})")
    except Exception as exc:
        print(f"  -> RAG retrieval notice: {exc}")

    # 4b. Semantic Preference Search
    db_query = "What database infrastructure should we provision?"
    selected_profile = await long_term_mem.get_profile(user_id=user_id, query=db_query)
    print(f"\n  Query: '{db_query}'")
    print(f"  -> Retrieved Profile Attributes: {selected_profile}")
    print("     (Notice: 'preferred_db' retrieved by semantic similarity; 'timezone' excluded)")

    # 4c. Episodic Memory Search
    inc_query = "How did we resolve the auth service incident?"
    try:
        episodic_results = await long_term_mem.search_episodic_memory(user_id=user_id, query=inc_query, limit=1)
        print(f"\n  Query: '{inc_query}'")
        for chunk in episodic_results:
            print(f"  -> Episodic Chunk: '{chunk}'")
    except Exception as exc:
        print(f"  -> Episodic search notice: {exc}")

    # -----------------------------------------------------------------------
    # 5. Production Agent with Dynamic Context Management
    # -----------------------------------------------------------------------
    print("\n[Step 4] Running Production Agent with Dynamic Retrieval Mode...")

    context_mgr = ContextManager(
        policy=ContextPolicy(
            max_tokens=4096,
            strategy=ContextStrategy.SLIDING_WINDOW,
            preserve_system_prompt=True,
            preserve_last_n_messages=4,
            memory_retrieval_mode="per_iteration",
            memory_placement="user_turn",
        )
    )

    agent = Agent(
        name="EnterpriseSecurityCopilot",
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        system_prompt=(
            "You are an enterprise AI security architect. "
            "Use 'search_knowledge_base' to check corporate policies. "
            "Use 'recall_memory' when you need past incident history or architecture decisions. "
            "Use 'save_memory' to record any new user preferences or constraints. "
            "Always follow saved formatting constraints."
        ),
        memory=InMemoryMemory(),
        long_term_memory=long_term_mem,
        retriever=retriever,
        retrieval_mode="tool",
        context_manager=context_mgr,
        tools=[
            create_save_memory_tool(long_term_mem),
            create_recall_memory_tool(long_term_mem),
        ],
    )

    try:
        session = agent.create_session(user_id=user_id)

        # Turn 1: Question matching embedded database preferences and policies
        print("\n--- TURN 1: User Request (Triggers Embedding Retrieval) ---")
        prompt1 = "What database should we deploy, and what is our data retention standard?"
        print(f"User: {prompt1}")
        res1 = await agent.run(prompt1, session=session)
        print(f"Agent Response:\n{res1.content}\n")

        # Turn 2: User records a new preference using save_memory tool
        print("--- TURN 2: Autonomous Fact Learning via save_memory Tool ---")
        prompt2 = "Please remember that all our production services must use Python 3.12+."
        print(f"User: {prompt2}")
        res2 = await agent.run(prompt2, session=session)
        print(f"Agent Response:\n{res2.content}\n")

        # Turn 3: Recall episodic history
        print("--- TURN 3: Episodic Recall via recall_memory Tool ---")
        prompt3 = "What past outage did we have with auth tokens and how was it solved?"
        print(f"User: {prompt3}")
        res3 = await agent.run(prompt3, session=session)
        print(f"Agent Response:\n{res3.content}\n")

        # Verify system prompt hygiene
        pinned = await long_term_mem.get_pinned_profile(user_id=user_id)
        print("-" * 75)
        print("System Prompt Pinned Profile (Fixed, Minimal):")
        for k, v in pinned.items():
            print(f"  {k}: {v}")
        print("All episodic history and dynamic preferences were retrieved via vector embeddings.")
        print("=" * 75)

    finally:
        await agent.aclose()


if __name__ == "__main__":
    asyncio.run(main())
