"""Long-term memory surviving across sessions."""

import asyncio
import inspect
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from .base import MemoryStore
from .policy import MemoryPolicy, ProfilePolicy
from .sanitizer import MemorySanitizer
from ..vector.base import VectorStore


class InMemoryStore:
    """Default in-memory implementation of MemoryStore protocol with strict tenant isolation."""

    def __init__(self):
        self._store: Dict[str, Dict[str, Any]] = {}

    async def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        return entry["value"] if entry else None

    async def add(self, key: str, value: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._store[key] = {"value": value, "metadata": metadata or {}}

    async def update(self, key: str, value: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
        if key in self._store:
            self._store[key]["value"] = value
            if metadata:
                self._store[key]["metadata"].update(metadata)
        else:
            await self.add(key, value, metadata)

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)

    async def delete_user_data(self, user_id: str) -> None:
        """Deletes all data associated with a user for privacy/GDPR compliance."""
        prefix = f"{user_id}:"
        to_delete = [
            k for k, item in self._store.items()
            if k.startswith(prefix) or item.get("metadata", {}).get("user_id") == user_id
        ]
        for k in to_delete:
            self._store.pop(k, None)

    async def search(self, query: str, limit: int = 5, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        query_words = set(re.findall(r"\w+", query.lower()))
        results = []
        uid_prefix = f"{user_id}:" if user_id else None

        for key, item in self._store.items():
            # Hard tenant/user scoping
            if uid_prefix:
                item_uid = item.get("metadata", {}).get("user_id")
                is_global = key.startswith("__global__:") or item_uid == "__global__"
                is_user = key.startswith(uid_prefix) or item_uid == user_id
                if not (is_user or is_global):
                    continue

            text = f"{key} {str(item['value'])}".lower()
            text_words = set(re.findall(r"\w+", text))
            match_score = sum(1 for w in query_words if w in text_words)
            if match_score > 0:
                results.append({"key": key, "value": item["value"], "score": match_score})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


class LongTermMemory:
    """Manages three-tier long-term cognitive memory.

    Tier 1 — Pinned Profile (always_include_keys):
        Deterministic key-value attributes such as role, response_format, and
        hard constraints.  These are small, stable, and injected verbatim into
        the system prompt on every turn.  Size is strictly bounded by design.

    Tier 2 — Semantic Preference Store (non-pinned attributes):
        User preferences that grow over time (timezone, coding_style, tool_preference,
        language, etc.).  Each attribute is embedded with the configured embedder
        and stored in a separate per-user vector index.  Only the attributes
        semantically relevant to the current query are surfaced — preventing
        unbounded system prompt inflation as the preference catalogue grows.

    Tier 3 — Episodic Memory (vector store):
        Historical decisions, incidents, and unstructured contextual notes.
        Ranked via tri-factor composite scoring (semantic similarity + exponential
        recency decay + salience) and retrieved on-demand via RecallMemoryTool
        or per-iteration refresh in per_iteration retrieval mode.
    """

    def __init__(
        self,
        store: Optional[MemoryStore] = None,
        episodic_store: Optional[VectorStore] = None,
        preference_store: Optional[VectorStore] = None,
        profile_policy: Optional[ProfilePolicy] = None,
        episodic_policy: Optional[MemoryPolicy] = None,
    ):
        self.store: MemoryStore = store or InMemoryStore()
        self.episodic_store: Optional[VectorStore] = episodic_store
        # Semantic vector index for non-pinned profile attributes (Tier 2)
        self.preference_store: Optional[VectorStore] = preference_store
        self.profile_policy: Optional[ProfilePolicy] = profile_policy
        self.episodic_policy: Optional[MemoryPolicy] = episodic_policy
        # Partitioned User Profile Storage: user_id -> {key: value}
        self._profiles: Dict[str, Dict[str, Any]] = {}
        # Partitioned Attribute Metadata: user_id -> {key: metadata}
        self._profile_metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # Per-user concurrency locks
        self._locks: Dict[str, asyncio.Lock] = {}

    def _get_user_lock(self, user_id: str) -> asyncio.Lock:
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()
        return self._locks[user_id]

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------
    def _pinned_keys(self) -> Set[str]:
        if self.profile_policy and self.profile_policy.always_include_keys:
            return set(self.profile_policy.always_include_keys)
        return {"role", "user_role", "tone", "formatting", "safety_rules", "response_format"}

    async def _embed_text(self, text: str) -> Optional[List[float]]:
        """Produces an embedding vector using the preference_store's embedder.

        Falls back to SimpleEmbedder when no real embedder is configured so the
        system stays functional in local / test environments.
        """
        if self.preference_store is None:
            return None
        try:
            if hasattr(self.preference_store, "embed"):
                return await self.preference_store.embed(text)
            from ..vector.embeddings import SimpleEmbedder
            return await SimpleEmbedder().embed(text)
        except Exception:
            return None

    # -----------------------------------------------------------------------
    # Tier 1 + Tier 2: User Profile Attributes
    # -----------------------------------------------------------------------
    async def add_profile_attribute(
        self,
        user_id: Optional[str],
        key: str,
        value: Any,
        metadata: Optional[Dict[str, Any]] = None,
        priority: int = 1,
        category: Optional[str] = None,
    ) -> None:
        """Stores a persistent user profile attribute with hygiene sanitization.

        Pinned keys (always_include_keys) are stored in the deterministic dict only.
        Non-pinned keys are stored in the dict AND indexed into the semantic
        preference_store so they can be retrieved by embedding similarity.
        """
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        # Sanitize value and secret masking
        clean_value, clean_meta = MemorySanitizer.sanitize_entry(
            value,
            metadata=metadata,
            source="profile_attribute",
        )

        async with self._get_user_lock(uid):
            if uid not in self._profiles:
                self._profiles[uid] = {}
                self._profile_metadata[uid] = {}

            self._profiles[uid][key] = clean_value

            clean_meta.setdefault("last_updated_at", time.time())
            clean_meta.setdefault("priority", priority)
            clean_meta["user_id"] = uid
            clean_meta["profile_key"] = key
            if category:
                clean_meta["category"] = category
            self._profile_metadata[uid][key] = clean_meta

            await self.store.add(f"{uid}:{key}", clean_value, clean_meta)

            # Index non-pinned attributes into the semantic preference store
            pinned = self._pinned_keys()
            if key not in pinned and self.preference_store is not None:
                pref_text = f"{key}: {clean_value}"
                embedding = await self._embed_text(pref_text)
                if embedding is not None:
                    from ..vector.base import VectorItem
                    item = VectorItem(
                        text=pref_text,
                        embedding=embedding,
                        metadata=clean_meta,
                        namespace=f"pref:{uid}",
                    )
                    try:
                        await self.preference_store.add([item])
                    except Exception:
                        pass  # Non-fatal: dict store always has the value

    async def get_profile(
        self,
        user_id: Optional[str] = None,
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns profile attributes for the given user.

        When a query is supplied and a preference_store is configured, non-pinned
        attributes are retrieved via semantic similarity instead of flat enumeration.
        This means only preferences relevant to the current query are included,
        regardless of how large the total preference catalogue has grown.

        When no preference_store is configured, falls back to the previous
        token-budgeted relevance gating (fully backward compatible).
        """
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        profile: Dict[str, Any] = dict(self._profiles.get("__global__", {}))
        if uid != "__global__" and uid in self._profiles:
            profile.update(self._profiles[uid])

        # --- Always include pinned keys verbatim ---
        pinned_keys = self._pinned_keys()
        pinned: Dict[str, Any] = {k: v for k, v in profile.items() if k in pinned_keys}

        # --- Non-pinned resolution ---
        if self.preference_store is not None and query:
            # Semantic retrieval: embed the query and find the most relevant preferences
            query_emb = await self._embed_text(query)
            if query_emb is not None:
                try:
                    max_tokens = (self.profile_policy.max_profile_tokens if self.profile_policy else 500)
                    # Retrieve up to 20 candidates, then apply token budget
                    results = await self.preference_store.search(
                        query_embedding=query_emb,
                        top_k=20,
                        filter={"user_id": uid},
                    )
                    def _est(k: str, v: Any) -> int:
                        return max(1, len(f"{k}: {v}") // 4)

                    pinned_tokens = sum(_est(k, v) for k, v in pinned.items())
                    remaining = max(0, max_tokens - pinned_tokens)
                    used = 0
                    for r in results:
                        pref_key = r.metadata.get("profile_key", "")
                        if pref_key in pinned_keys or pref_key in pinned:
                            continue  # already included or is a pinned key
                        pref_val = profile.get(pref_key)
                        if pref_val is None:
                            continue
                        t = _est(pref_key, pref_val)
                        if used + t <= remaining:
                            pinned[pref_key] = pref_val
                            used += t
                except Exception:
                    pass  # Non-fatal: return pinned only
            return pinned

        # --- No preference_store: use existing token-budgeted gating (backward compat) ---
        if not self.profile_policy:
            # Safety cap: without a ProfilePolicy there is no token budget, so the entire
            # profile would be injected verbatim into every prompt. Cap by estimated token
            # count to avoid unbounded growth silently inflating cost and latency.
            _MAX_UNCONFIGURED_TOKENS = 2_000  # ~8 KB of text — generous but bounded
            total_est = sum(max(1, len(f"{k}: {v}") // 4) for k, v in profile.items())
            if total_est <= _MAX_UNCONFIGURED_TOKENS:
                return profile

            # Trim to budget preserving insertion order
            from ..observability.logger import adk_logger
            adk_logger.warning(
                f"Long-term profile for user '{uid}' exceeds the {_MAX_UNCONFIGURED_TOKENS}-token "
                f"safety cap ({total_est} estimated tokens) and will be truncated. "
                "Configure a ProfilePolicy with max_profile_tokens to suppress this warning "
                "and control which attributes are included."
            )
            capped: Dict[str, Any] = {}
            used = 0
            for k, v in profile.items():
                t = max(1, len(f"{k}: {v}") // 4)
                if used + t > _MAX_UNCONFIGURED_TOKENS:
                    break
                capped[k] = v
                used += t
            return capped


        max_tokens = self.profile_policy.max_profile_tokens
        always_include = self.profile_policy.always_include_keys or set()

        candidate_items: List[Tuple[str, Any]] = [
            (k, v) for k, v in profile.items() if k not in always_include
        ]

        def _estimate_tokens(k: str, v: Any) -> int:
            return max(1, len(f"{k}: {v}") // 4)

        pinned_tokens = sum(_estimate_tokens(k, v) for k, v in pinned.items())
        remaining_budget = max(0, max_tokens - pinned_tokens)

        candidates_tokens = sum(_estimate_tokens(k, v) for k, v in candidate_items)
        if candidates_tokens <= remaining_budget:
            res = dict(pinned)
            res.update(candidate_items)
            return res

        if query and self.profile_policy.gating_strategy in ("keyword", "semantic"):
            query_words = set(re.findall(r"\w+", query.lower()))
            scored_candidates = []
            for k, v in candidate_items:
                attr_text = f"{k} {v}".lower()
                attr_words = set(re.findall(r"\w+", attr_text))
                overlap = len(query_words & attr_words)
                meta = self._profile_metadata.get(uid, {}).get(k, {})
                priority_val = meta.get("priority", 1)
                score = (overlap * 2.0) + priority_val
                scored_candidates.append((score, k, v))
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            candidate_items = [(k, v) for _, k, v in scored_candidates]
        else:
            def _candidate_rank(item: Tuple[str, Any]) -> Tuple[int, float]:
                k, _ = item
                meta = self._profile_metadata.get(uid, {}).get(k, {})
                return (meta.get("priority", 1), meta.get("last_updated_at", 0))
            candidate_items.sort(key=_candidate_rank, reverse=True)

        selected: Dict[str, Any] = dict(pinned)
        current_tokens = pinned_tokens
        for k, v in candidate_items:
            t = _estimate_tokens(k, v)
            if current_tokens + t <= max_tokens:
                selected[k] = v
                current_tokens += t

        return selected

    async def delete_profile_attribute(self, user_id: Optional[str], key: str) -> None:
        """Deletes a user profile attribute."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")
        if uid in self._profiles:
            self._profiles[uid].pop(key, None)
        if uid in self._profile_metadata:
            self._profile_metadata[uid].pop(key, None)
        await self.store.delete(f"{uid}:{key}")

    async def get_pinned_profile(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Returns only the always_include_keys (pinned) profile attributes.

        Used for static system prompt injection in dynamic and per_iteration
        retrieval modes.  Size is fixed regardless of total profile growth.

        Falls back to the full profile when no ProfilePolicy is configured
        to preserve backward compatibility.
        """
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        profile: Dict[str, Any] = dict(self._profiles.get("__global__", {}))
        if uid != "__global__" and uid in self._profiles:
            profile.update(self._profiles[uid])

        if not self.profile_policy:
            # Keep dynamic and per-iteration modes bounded too. These entries
            # are injected into every loop prompt just like the static profile.
            max_tokens = 2_000
            capped: Dict[str, Any] = {}
            used = 0
            for key, value in profile.items():
                tokens = max(1, len(f"{key}: {value}") // 4)
                if used + tokens > max_tokens:
                    break
                capped[key] = value
                used += tokens
            return capped

        pinned_keys: Set[str] = self.profile_policy.always_include_keys or set()
        return {k: v for k, v in profile.items() if k in pinned_keys}

    # -----------------------------------------------------------------------
    # Tier 3: Episodic Semantic Memory
    # -----------------------------------------------------------------------
    async def add_episodic_memory(
        self,
        user_id: Optional[str],
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        salience: Optional[float] = None,
    ) -> None:
        """Stores an episodic memory chunk into the vector store with temporal, provenance and sanitization metadata."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        clean_content, clean_meta = MemorySanitizer.sanitize_entry(
            content,
            metadata=metadata,
            source="episodic_memory",
        )

        now = time.time()
        clean_meta["user_id"] = uid
        clean_meta.setdefault("created_at", now)
        clean_meta.setdefault("last_accessed_at", now)
        clean_meta.setdefault("access_count", 1)
        clean_meta.setdefault("salience_score", salience if salience is not None else clean_meta.get("salience_score", 5.0))
        clean_meta.setdefault("is_archived", False)

        if self.episodic_store:
            await self.episodic_store.add_documents([clean_content], metadatas=[clean_meta])
        else:
            await self.store.add(f"{uid}:episodic:{id(clean_content)}", clean_content, clean_meta)

    async def search_episodic_memory(
        self,
        user_id: Optional[str],
        query: str,
        limit: int = 5,
        include_archived: bool = False,
    ) -> List[str]:
        """Searches episodic memory via tri-factor composite scoring:
        Score = w_sim * Similarity + w_rec * Recency + w_sal * Salience
        and reinforces accessed memories.
        """
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        policy = self.episodic_policy or MemoryPolicy()
        w_sim = policy.similarity_weight
        w_rec = policy.recency_weight
        w_sal = policy.salience_weight
        decay_rate = policy.decay_rate_per_hour
        auto_reinforce = policy.auto_reinforce

        if self.episodic_store:
            if hasattr(self.episodic_store, "embed"):
                query_emb = await self.episodic_store.embed(query)
            else:
                from ..vector.embeddings import SimpleEmbedder
                query_emb = await SimpleEmbedder().embed(query)

            candidate_limit = max(limit * 3, 10)
            results = await self.episodic_store.search(
                query_embedding=query_emb,
                top_k=candidate_limit,
                filter={"user_id": uid},
            )

            now = time.time()
            scored_candidates = []

            for r in results:
                meta = r.metadata or {}
                if not include_archived and meta.get("is_archived", False):
                    continue

                sim = max(0.0, min(1.0, float(r.score)))

                last_acc = float(meta.get("last_accessed_at", meta.get("created_at", now)))
                elapsed_hours = max(0.0, (now - last_acc) / 3600.0)
                recency = math.exp(-decay_rate * elapsed_hours)

                salience = float(meta.get("salience_score", 5.0)) / 10.0

                composite = (w_sim * sim) + (w_rec * recency) + (w_sal * salience)
                scored_candidates.append((composite, r))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            top_results = [r for _, r in scored_candidates[:limit]]

            if auto_reinforce:
                for r in top_results:
                    if hasattr(r, "metadata") and isinstance(r.metadata, dict):
                        r.metadata["last_accessed_at"] = now
                        r.metadata["access_count"] = r.metadata.get("access_count", 0) + 1

            return [r.item.content for r in top_results]
        return []

    # -----------------------------------------------------------------------
    # Unified Retrieval & Backward Compatibility
    # -----------------------------------------------------------------------
    async def add_fact(
        self,
        key: str,
        value: Any,
        metadata: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> None:
        """Stores a persistent fact or preference (profile attribute)."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")
        clean_val, clean_meta = MemorySanitizer.sanitize_entry(value, metadata=metadata, source="fact")
        await self.add_profile_attribute(uid, key, clean_val, clean_meta)
        await self.store.add(f"{uid}:{key}", clean_val, clean_meta)

    async def get_fact(self, key: str, user_id: Optional[str] = None) -> Optional[Any]:
        """Retrieves a persistent fact by key."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")
        if uid in self._profiles and key in self._profiles[uid]:
            return self._profiles[uid][key]
        val = await self.store.get(f"{uid}:{key}")
        if val is not None:
            return val
        return await self.store.get(key)

    async def delete_fact(self, key: str, user_id: Optional[str] = None) -> None:
        """Deletes a persistent fact."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")
        if uid in self._profiles:
            self._profiles[uid].pop(key, None)
        await self.store.delete(f"{uid}:{key}")
        await self.store.delete(key)

    async def delete_user_data(self, user_id: str) -> None:
        """Cascading deletion of all user data across profiles, underlying stores, and vector indexes."""
        uid = str(user_id or "__global__")
        async with self._get_user_lock(uid):
            self._profiles.pop(uid, None)
            self._profile_metadata.pop(uid, None)

            if hasattr(self.store, "delete_user_data"):
                await self.store.delete_user_data(uid)
            elif hasattr(self.store, "delete"):
                # Fallback: remove prefixed keys if store exposes dict
                items = getattr(self.store, "_store", {})
                prefixed_keys = [k for k in list(items.keys()) if k.startswith(f"{uid}:")]
                for k in prefixed_keys:
                    await self.store.delete(k)

            if self.preference_store and hasattr(self.preference_store, "delete"):
                try:
                    await self.preference_store.delete(filter={"user_id": uid})
                except Exception:
                    pass

            if self.episodic_store and hasattr(self.episodic_store, "delete"):
                try:
                    await self.episodic_store.delete(filter={"user_id": uid})
                except Exception:
                    pass

    async def retrieve_relevant_facts(
        self,
        query: str,
        limit: int = 5,
        user_id: Optional[str] = None,
    ) -> List[str]:
        """Retrieves facts relevant to a given query string, scoped by user_id if provided."""
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")

        try:
            results = await self.store.search(query, limit=limit, user_id=uid)
        except TypeError:
            results = await self.store.search(query, limit=limit)

        filtered = []
        for r in results:
            k = r["key"]
            if k.startswith(f"{uid}:") or k.startswith("__global__:") or (":" not in k and uid == "__global__"):
                clean_k = k.split(":", 1)[1] if ":" in k else k
                filtered.append(f"{clean_k}: {r['value']}")
        return filtered

    async def retrieve_user_context(
        self,
        user_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 5,
    ) -> List[str]:
        """Assembles deterministic profile attributes plus query-relevant episodic memories.

        Used in static retrieval mode for full backward compatibility.
        """
        entries: List[str] = []

        # 1. Profile attributes (semantic if preference_store is configured, otherwise token-gated)
        profile = await self.get_profile(user_id, query=query)
        for k, v in profile.items():
            entries.append(f"{k}: {v}")

        # 2. Episodic semantic memories if query provided and vector store active
        if query and user_id and self.episodic_store:
            try:
                episodic = await self.search_episodic_memory(user_id, query, limit=limit)
                for ep in episodic:
                    text = str(ep).strip()
                    entries.append(text if text.casefold().startswith("past context:") else f"Past Context: {text}")
            except Exception:
                pass

        # 3. Fallback to keyword search on underlying store if profile is empty
        if not entries and query:
            entries = await self.retrieve_relevant_facts(query, limit=limit, user_id=user_id)

        return entries
