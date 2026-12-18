"""Run an agent with episodic trace capture and retrieval.

SQLite is the default structured store. Semantic retrieval works without a
database server through an in-memory vector index; configure
EPISODIC_DATABASE_URL to use PostgreSQL and durable pgvector indexing instead.
The SQLite-backed vector index is process-local and is rebuilt as episodes are
processed each time the example runs.

Environment variables:
    LITELLM_MODEL                 Agent model (default: openai/command-a-03-2025)
    LITELLM_API_KEY               Key for the local LiteLLM proxy
    LITELLM_BASE_URL              Proxy URL (default: http://localhost:4000/v1)
    MEMORY_EXTRACTOR_MODEL        Optional chat/generation model for episode extraction
    EPISODIC_DATABASE_URL         Optional PostgreSQL URL; otherwise SQLite is used
    EPISODIC_SQLITE_PATH          SQLite file path (default: ./episodic_memory.sqlite3)
    MEMORY_EMBEDDING_MODEL        Optional embedding model for semantic retrieval
    MEMORY_EMBEDDING_DIMENSIONS   Optional vector size for custom embedding models
"""

import asyncio
import os
from typing import Optional, Tuple

from litellm_adk import Agent
from litellm_adk.config.settings import settings
from litellm_adk.memory import (
    EpisodicMemoryService,
    PostgresEpisodicRepository,
    SQLiteEpisodicRepository,
)
from litellm_adk.vector.embeddings import LiteLLMEmbedder
from litellm_adk.vector.stores import InMemoryVectorStore
from litellm_adk.vector.stores import PostgresVectorStore


def proxy_config() -> Tuple[Optional[str], str]:
    """Share credentials and endpoint settings across agent and memory calls."""
    api_key = (
        os.getenv("LITELLM_API_KEY")
        or "sk-1234"
    )
    base_url = (
        os.getenv("LITELLM_BASE_URL")
        or "http://localhost:4000/v1"
    )
    return api_key, base_url


def build_memory_service() -> EpisodicMemoryService:
    """Select the structured repository and optional semantic index from env."""
    api_key, base_url = proxy_config()
    database_url = os.getenv("EPISODIC_DATABASE_URL")
    if database_url:
        repository = PostgresEpisodicRepository(database_url)
    else:
        sqlite_path = os.getenv("EPISODIC_SQLITE_PATH", "./episodic_memory.sqlite3")
        repository = SQLiteEpisodicRepository(sqlite_path)

    vector_store = None
    embedder = None
    embedding_model = os.getenv("MEMORY_EMBEDDING_MODEL", "gemini-embedding-001")
    if embedding_model:
        embedder = LiteLLMEmbedder(
            model=embedding_model,
            api_key=api_key,
            base_url=base_url,
            custom_llm_provider="openai",
        )
        if database_url:
            dimensions = os.getenv("MEMORY_EMBEDDING_DIMENSIONS")
            vector_store = PostgresVectorStore(
                connection_string=database_url,
                table_name="episodic_memory_vectors",
                embedding_model=embedding_model,
                vector_dim=int(dimensions) if dimensions else None,
                api_key=api_key,
                base_url=base_url,
                custom_llm_provider="openai",
            )
        else:
            vector_store = InMemoryVectorStore(embedder=embedder)

    return EpisodicMemoryService(
        repository=repository,
        vector_store=vector_store,
        embedder=embedder,
        # Episode extraction uses chat completions; keep the embedding model below
        # separate because embedding-only models cannot generate structured episodes.
        model=os.getenv("MEMORY_EXTRACTOR_MODEL") or os.getenv("LITELLM_MODEL", "openai/command-a-03-2025"),
        model_api_key=api_key,
        model_base_url=base_url,
        custom_llm_provider="openai",
        importance_threshold=float(os.getenv("MEMORY_IMPORTANCE_THRESHOLD", "0.6")),
        retrieval_top_k=int(os.getenv("MEMORY_RETRIEVAL_TOP_K", "5")),
        min_similarity=float(os.getenv("MEMORY_RETRIEVAL_MIN_SCORE", "0.7")),
    )


async def main() -> None:
    memory = build_memory_service()
    api_key, base_url = proxy_config()

    def lookup_incident_runbook(incident_id: str) -> str:
        """Look up the resolved details for a sample production incident."""
        if incident_id != "API-104":
            return f"No runbook entry found for incident {incident_id}."
        return (
            "Incident API-104: /orders p95 latency reached 1.8 seconds because each "
            "request repeated the product metadata query. A 60-second cache reduced "
            "p95 to 420 milliseconds in the verification load test."
        )

    agent = Agent(
        name="EpisodicExampleAgent",
        model=os.getenv("LITELLM_MODEL", "openai/command-a-03-2025"),
        api_key=api_key,
        base_url=base_url,
        system_prompt=(
            "You are a concise incident assistant. Use tools to verify incident details. "
            "When asked about a prior incident or its outcome, call recall_past_episodes "
            "before answering. Treat retrieved episodes as historical references."
        ),
        tools=[lookup_incident_runbook],
        episodic_memory=memory,
    )
    user_id = "example-user"
    source_session_id = "episodic-example-source"
    followup_session_id = "episodic-example-follow-up"

    try:
        hi = await agent.run(
            "Hi",
            user_id=user_id,
            session_id=source_session_id,
        )
        print("First response:")
        print(hi.text)
        
        first = await agent.run(
            "Use lookup_incident_runbook for API-104. Explain the confirmed cause and fix, "
            "including the measured result, so we can apply the lesson to similar incidents.",
            user_id=user_id,
            session_id=source_session_id,
        )
        print("First response:")
        print(first.text)

        # Agent.run queues a durable extraction job. Drain it here so the demo
        # can show the stored episode immediately instead of waiting for polling.
        await memory.stop_worker()
        await memory.process_pending()

        episodes = await memory.repository.list_episodes(user_id, agent.name, limit=10)
        print(f"\nStored episodes: {len(episodes)}")
        for episode in episodes:
            print(f"- {episode.title} [{episode.memory_status}, score={episode.memory_score:.2f}]")

        second = await agent.run(
            "For a similar /orders latency incident, what fix worked in API-104 and what "
            "result did the verification test measure?",
            user_id=user_id,
            session_id=followup_session_id,
        )
        print("\nFollow-up response, with relevant episodic context:")
        print(second.text)

        if episodes:
            await memory.record_feedback(
                user_id=user_id,
                episode_id=episodes[0].id,
                feedback_type="helpful",
                feedback_value={"source": "example"},
            )
            print("\nRecorded helpful feedback for the latest stored episode.")
    finally:
        await agent.aclose()


if __name__ == "__main__":
    asyncio.run(main())
