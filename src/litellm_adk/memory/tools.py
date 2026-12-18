"""Agent tools for explicit, model-driven long-term memory operations."""

from typing import List, Optional
from .long_term import LongTermMemory
from ..tools.base import Tool, ToolPermission


class SaveMemoryTool(Tool):
    """First-class Agent Tool enabling the LLM to commit durable facts, constraints,
    or user preferences to long-term memory autonomously.
    """

    def __init__(
        self,
        memory: LongTermMemory,
        name: str = "save_memory",
        description: Optional[str] = None,
    ):
        self.memory = memory

        tool_desc = description or (
            "Stores a durable user preference, technical constraint, decision, or persistent fact "
            "into long-term memory for cross-session recall. Call this tool only when the user states "
            "a permanent fact or preference, NOT for temporary conversational chatter."
        )

        async def _save_memory_fn(
            fact: str,
            category: str = "general",
            salience: int = 5,
            is_profile_attribute: bool = False,
            key: Optional[str] = None,
            user_id: Optional[str] = None,
        ) -> str:
            """Saves a durable fact or preference to long-term cognitive memory.

            Args:
                fact: The concise declarative fact, rule, or preference to store.
                category: Classification tag (e.g. 'coding', 'architecture', 'user_preference').
                salience: Importance scale from 1 (minor detail) to 10 (critical architectural rule).
                is_profile_attribute: If True, saves to the deterministic profile store; otherwise saves to episodic memory.
                key: Required if is_profile_attribute is True (e.g. 'coding_style', 'database_engine').
                user_id: Optional user identifier; defaults to current session user.
            """
            from ..session.session import current_user_id
            uid = str(user_id or current_user_id.get() or "__global__")

            if is_profile_attribute or bool(key) or category in ("user_preference", "preference", "formatting", "role"):
                attr_key = key or (fact.split(":")[0].strip() if ":" in fact else "preference")
                await self.memory.add_profile_attribute(
                    user_id=uid,
                    key=attr_key,
                    value=fact,
                    category=category,
                    priority=salience,
                )
                return f"Saved profile attribute '{attr_key}' for user '{uid}'."
            else:
                await self.memory.add_episodic_memory(
                    user_id=uid,
                    content=fact,
                    metadata={"category": category},
                    salience=float(salience),
                )
                return f"Stored episodic memory chunk for user '{uid}' with salience {salience}."

        super().__init__(
            func=_save_memory_fn,
            name=name,
            description=tool_desc,
            permissions={ToolPermission.WRITE},
        )


class RecallMemoryTool(Tool):
    """First-class Agent Tool enabling the LLM to explicitly search episodic long-term
    memory on-demand during its reasoning loop.

    This replaces the static pre-injection pattern: instead of stapling a potentially
    irrelevant episodic snapshot into the system prompt before the loop, the model calls
    this tool at the precise moment it determines past context is needed.  The result
    arrives as a standard tool message in the conversation thread — visible, auditable,
    and semantically targeted to the actual question.
    """

    def __init__(
        self,
        memory: LongTermMemory,
        name: str = "recall_memory",
        description: Optional[str] = None,
        default_limit: int = 5,
    ):
        self.memory = memory

        tool_desc = description or (
            "Searches long-term episodic memory for past conversations, decisions, facts, or context "
            "relevant to the current question. Call this tool when the user refers to something discussed "
            "in a previous session, or when historical context would improve your answer. "
            "Returns the most relevant past memory entries ranked by recency and semantic relevance."
        )

        async def _recall_memory_fn(
            query: str,
            limit: int = default_limit,
            user_id: Optional[str] = None,
        ) -> str:
            """Retrieves relevant episodic memory entries for the given query.

            Args:
                query: The search query describing what past context you are looking for.
                limit: Maximum number of memory entries to return (1-20).
                user_id: Optional user identifier; defaults to current session user.
            """
            from ..session.session import current_user_id
            uid = str(user_id or current_user_id.get() or "__global__")

            # Clamp limit to a sane range
            limit = max(1, min(20, int(limit)))

            results: List[str] = await self.memory.search_episodic_memory(
                user_id=uid,
                query=query,
                limit=limit,
            )

            if not results:
                return "No relevant past memories found for that query."

            lines = [f"[{i + 1}] {entry}" for i, entry in enumerate(results)]
            return "Recalled episodic memories:\n" + "\n".join(lines)

        super().__init__(
            func=_recall_memory_fn,
            name=name,
            description=tool_desc,
            permissions={ToolPermission.READ},
        )


def create_save_memory_tool(memory: LongTermMemory) -> SaveMemoryTool:
    """Factory helper to create a SaveMemoryTool instance bound to a LongTermMemory."""
    return SaveMemoryTool(memory=memory)


def create_recall_memory_tool(
    memory: LongTermMemory,
    default_limit: int = 5,
) -> RecallMemoryTool:
    """Factory helper to create a RecallMemoryTool instance bound to a LongTermMemory."""
    return RecallMemoryTool(memory=memory, default_limit=default_limit)
