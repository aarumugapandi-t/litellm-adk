"""Contextual query rewriting to prevent query disconnect in multi-turn dialogues."""

import re
from typing import Any, Dict, List, Optional


class ContextualQueryRewriter:
    """Reformulates ambiguous or anaphoric multi-turn queries into standalone

    semantic search queries to ensure high-recall memory and document retrieval.
    """

    ANAPHORIC_TRIGGERS = {
        "it", "that", "this", "those", "these", "them",
        "yes", "no", "sure", "ok", "okay", "proceed",
        "option", "first", "second", "third", "latter", "former",
        "again", "same",
    }

    @classmethod
    def is_anaphoric_or_brief(cls, query: str) -> bool:
        """Determines if a query requires context enrichment for semantic search."""
        words = re.findall(r"\b\w+\b", query.lower())
        if len(words) <= 4:
            return True
        # For medium queries (<= 8 words), check for anaphoric pronouns or selection triggers
        if len(words) <= 8 and any(w in cls.ANAPHORIC_TRIGGERS for w in words):
            return True
        return False

    @classmethod
    async def rewrite_query(
        cls,
        current_query: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        model: Optional[Any] = None,
    ) -> str:
        """Rewrites a conversational query into a standalone retrieval query using dialogue context.

        Args:
            current_query: The active user turn text.
            conversation_history: List of prior message dicts.
            model: Optional Model instance for LLM-driven query rewriting.

        Returns:
            A standalone query optimized for semantic vector search.
        """
        if not conversation_history or not cls.is_anaphoric_or_brief(current_query):
            return current_query

        # Extract recent conversational turns (last 2 user/assistant turns)
        recent_context: List[str] = []
        for msg in reversed(conversation_history[-4:]):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                role = msg.get("role", "turn")
                recent_context.insert(0, f"{role}: {content.strip()}")

        if not recent_context:
            return current_query

        # LLM-driven rewrite if model provided
        if model is not None and hasattr(model, "generate"):
            try:
                system_inst = (
                    "You are a query reformulation assistant. Given the recent dialogue context and current prompt, "
                    "output ONLY a concise, standalone semantic search query capturing the core subject, entity, or question. "
                    "Do not answer the prompt, and do not output any explanation."
                )
                dialogue_text = "\n".join(recent_context)
                rewrite_prompt = f"{dialogue_text}\nuser: {current_query}\nStandalone search query:"
                resp = await model.generate(
                    messages=[
                        {"role": "system", "content": system_inst},
                        {"role": "user", "content": rewrite_prompt},
                    ],
                    max_tokens=60,
                    temperature=0.0,
                )
                rewritten = resp.content.strip() if hasattr(resp, "content") else str(resp).strip()
                if rewritten and len(rewritten) > 3:
                    return rewritten.replace('"', '')
            except Exception:
                pass  # Fall back to heuristic fusion

        # Heuristic Contextual Fusion
        # Extract salient technical keywords from recent turns in order of appearance
        context_str = " ".join(recent_context)
        tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_.-]{2,}\b", context_str)
        stop_words = {
            "user", "assistant", "system", "please", "thanks", "thank", "hello",
            "would", "could", "should", "about", "there", "their", "where", "which",
            "these", "those", "called", "invoked", "action", "tools", "with", "need",
            "help", "that", "this", "from", "have", "been", "will", "what"
        }
        seen = set()
        salient_keywords: List[str] = []
        for t in tokens:
            t_lower = t.lower()
            if t_lower not in stop_words and len(t) >= 3 and t_lower not in seen:
                seen.add(t_lower)
                salient_keywords.append(t)

        if salient_keywords:
            domain_terms = [t for t in salient_keywords if t[0].isupper() or "_" in t or "." in t]
            other_terms = [t for t in salient_keywords if t not in domain_terms]
            ordered = (domain_terms + other_terms)[:6]
            return f"{current_query} {' '.join(ordered)}".strip()

        return current_query
