"""Memory consolidation, deduplication, and forgetting engine."""

import time
from typing import Any, Dict, List, Optional
from .long_term import LongTermMemory
from ..observability.logger import adk_logger


class MemoryConsolidator:
    """Asynchronous and on-demand pipeline to consolidate long-term memory:
    
    1. Deduplication and reconciliation of user profile attributes.
    2. Archiving low-utility, stale episodic memories to maintain vector index quality.
    3. Memory statistics and audit reporting.
    """

    def __init__(self, memory: LongTermMemory):
        self.memory = memory

    async def deduplicate_profile(self, user_id: str) -> Dict[str, Any]:
        """Reconciles redundant keys in user profile attributes."""
        uid = str(user_id or "__global__")
        profile = self.memory._profiles.get(uid, {})
        metadata = self.memory._profile_metadata.get(uid, {})

        initial_count = len(profile)
        normalized_map: Dict[str, List[str]] = {}
        for k in list(profile.keys()):
            norm_k = k.strip().lower()
            normalized_map.setdefault(norm_k, []).append(k)

        merged_count = 0
        for norm_k, actual_keys in normalized_map.items():
            if len(actual_keys) > 1:
                sorted_keys = sorted(
                    actual_keys,
                    key=lambda k: (
                        metadata.get(k, {}).get("last_updated_at", 0),
                        metadata.get(k, {}).get("priority", 1),
                    ),
                    reverse=True,
                )
                winner_key = sorted_keys[0]
                winner_val = profile[winner_key]
                winner_meta = metadata.get(winner_key, {})

                for loser_key in sorted_keys[1:]:
                    await self.memory.delete_profile_attribute(uid, loser_key)
                    merged_count += 1

                await self.memory.add_profile_attribute(
                    uid,
                    winner_key,
                    winner_val,
                    metadata=winner_meta,
                )

        return {
            "initial_keys": initial_count,
            "deduplicated_count": merged_count,
            "remaining_keys": len(self.memory._profiles.get(uid, {})),
        }

    async def archive_stale_memories(
        self,
        user_id: str,
        max_age_days: float = 30.0,
        max_access_count: int = 1,
    ) -> int:
        """Marks low-utility episodic memories as archived if they exceed max_age_days
        and have not been reinforced (access_count <= max_access_count)."""
        uid = str(user_id or "__global__")
        now = time.time()
        max_age_seconds = max_age_days * 86400.0
        archived_count = 0

        store = self.memory.episodic_store
        if not store:
            return 0

        items_dict = getattr(store, "_items", {})
        for item_id, item in items_dict.items():
            meta = getattr(item, "metadata", {})
            if meta.get("user_id") != uid:
                continue

            if meta.get("is_archived", False):
                continue

            created = float(meta.get("created_at", now))
            last_accessed = float(meta.get("last_accessed_at", created))
            accesses = int(meta.get("access_count", 1))

            elapsed = now - last_accessed
            if elapsed > max_age_seconds and accesses <= max_access_count:
                meta["is_archived"] = True
                archived_count += 1
                adk_logger.debug(
                    f"Archived stale episodic memory {item_id} (user={uid}, age_days={elapsed/86400:.1f}, accesses={accesses})"
                )

        return archived_count

    async def consolidate_memories(
        self,
        user_id: str,
        archive_stale_days: float = 30.0,
        max_access_count: int = 1,
    ) -> Dict[str, Any]:
        """Runs the complete memory consolidation pipeline for a user."""
        dedup_res = await self.deduplicate_profile(user_id)
        archived_count = await self.archive_stale_memories(
            user_id,
            max_age_days=archive_stale_days,
            max_access_count=max_access_count,
        )

        return {
            "status": "success",
            "user_id": user_id,
            "profile_deduplication": dedup_res,
            "archived_episodic_count": archived_count,
            "timestamp": time.time(),
        }
