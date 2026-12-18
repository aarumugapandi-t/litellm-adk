"""Memory policy configurations and strategy definitions."""

from enum import Enum
from typing import Optional, Set
from pydantic import BaseModel, Field


class MemoryStrategy(str, Enum):
    """Strategies for selecting memory items to inject into agent context."""

    RECENT = "recent"
    SEMANTIC = "semantic"
    IMPORTANCE = "importance"
    HYBRID = "hybrid"


class ProfilePolicy(BaseModel):
    """Configuration governing deterministic user profile token budgeting and gating."""

    max_profile_tokens: int = Field(default=1000, ge=10, description="Max tokens allocated to user profile.")
    always_include_keys: Set[str] = Field(
        default_factory=lambda: {"role", "user_role", "tone", "formatting", "safety_rules", "response_format"},
        description="Keys pinned in context regardless of budget.",
    )
    gating_strategy: str = Field(
        default="semantic",
        description="Strategy for selecting attributes when budget exceeded ('all', 'keyword', 'semantic').",
    )
    relevance_threshold: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score for contextual attributes.",
    )


class MemoryPolicy(BaseModel):
    """Configuration governing memory ingestion, indexing, and retrieval thresholds."""

    memory_enabled: bool = Field(default=True, description="Whether memory is active.")
    strategy: MemoryStrategy = Field(default=MemoryStrategy.RECENT, description="Retrieval strategy.")
    max_memory_items: int = Field(default=10, description="Max memory items to include in context.")
    memory_relevance_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="Minimum relevance score.")
    automatic_memory_extraction: bool = Field(default=False, description="Extract facts automatically from turns.")
    memory_write_policy: str = Field(default="always", description="When to persist memory ('always', 'explicit').")
    memory_read_policy: str = Field(default="relevant", description="How to read memory ('all', 'relevant').")

    # Profile & Episodic Scoring Policies
    profile_policy: Optional[ProfilePolicy] = Field(
        default=None,
        description="Policy governing deterministic user profile sizing and gating.",
    )
    similarity_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight for vector similarity in episodic ranking.")
    recency_weight: float = Field(default=0.3, ge=0.0, le=1.0, description="Weight for exponential recency decay in episodic ranking.")
    salience_weight: float = Field(default=0.2, ge=0.0, le=1.0, description="Weight for salience score in episodic ranking.")
    decay_rate_per_hour: float = Field(default=0.001, ge=0.0, description="Exponential decay rate per hour for recency scoring.")
    auto_reinforce: bool = Field(default=True, description="Whether recalling a memory refreshes its last_accessed_at and access_count.")
