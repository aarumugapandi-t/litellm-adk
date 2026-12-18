"""Autonomous memory extraction pipeline."""

import re
from typing import Any, Dict, List, Optional
from .long_term import LongTermMemory
from .sanitizer import MemorySanitizer
from ..observability.logger import adk_logger


class MemoryExtractor:
    """Analyzes interaction turns to automatically extract durable user preferences,

    technical constraints, and factual assertions for long-term memory persistence.
    """

    PREFERENCE_PATTERNS = [
        re.compile(r"(?i)\bi\s+(?:(?:always\s+)?prefer|always\s+use|like|want)\s+([^.!?\n]+)"),
        re.compile(r"(?i)\bmy\s+(?:preference|timezone|role|coding\s+style|stack|environment)\s+is\s+([^.!?\n]+)"),
        re.compile(r"(?i)\b(?:remember\s+that|note\s+that)\s+([^.!?\n]+)"),
        re.compile(r"(?i)\bwe\s+(?:agreed|decided)\s+(?:on|to)\s+([^.!?\n]+)"),
    ]

    def __init__(self, memory: LongTermMemory, model: Optional[Any] = None):
        self.memory = memory
        self.model = model

    async def extract_from_turn(
        self,
        user_id: str,
        user_prompt: str,
        assistant_response: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extracts and commits durable memories from an interaction turn."""
        extracted: List[Dict[str, Any]] = []

        # 1. LLM-based extraction if model is available
        if self.model is not None and hasattr(self.model, "generate"):
            try:
                system_prompt = (
                    "You are a memory extraction component. Extract durable user preferences, technical constraints, "
                    "or project facts from the user statement. Output each fact on a new line prefixed with 'FACT: ' "
                    "or 'PREFERENCE: key=value'. If nothing durable is present, output 'NONE'."
                )
                user_content = f"User: {user_prompt}\nAssistant: {assistant_response or ''}"
                resp = await self.model.generate(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=150,
                    temperature=0.0,
                )
                output = resp.content if hasattr(resp, "content") else str(resp)
                for line in output.split("\n"):
                    line = line.strip()
                    if line.startswith("PREFERENCE:"):
                        pref = line[len("PREFERENCE:"):].strip()
                        if "=" in pref:
                            k, v = pref.split("=", 1)
                            clean_k = k.strip().lower()
                            clean_v = v.strip()
                            await self.memory.add_profile_attribute(
                                user_id=user_id,
                                key=clean_k,
                                value=clean_v,
                                category="user_preference",
                                priority=7,
                            )
                            extracted.append({"type": "preference", "key": clean_k, "value": clean_v})
                    elif line.startswith("FACT:"):
                        fact = line[len("FACT:"):].strip()
                        if fact and fact.upper() != "NONE":
                            await self.memory.add_episodic_memory(
                                user_id=user_id,
                                content=fact,
                                metadata={"extracted": True, "source": "agent_inference"},
                                salience=6.0,
                            )
                            extracted.append({"type": "fact", "content": fact})
                if extracted:
                    return extracted
            except Exception as e:
                adk_logger.warning(f"LLM memory extraction failed: {e}. Falling back to pattern rules.")

        # 2. Rule-based heuristic extraction fallback
        if isinstance(user_prompt, str):
            for pattern in self.PREFERENCE_PATTERNS:
                match = pattern.search(user_prompt)
                if match:
                    fact_candidate = match.group(0).strip()
                    clean_content, meta = MemorySanitizer.sanitize_entry(
                        fact_candidate,
                        source="agent_inference",
                    )
                    await self.memory.add_episodic_memory(
                        user_id=user_id,
                        content=clean_content,
                        metadata=meta,
                        salience=6.0,
                    )
                    extracted.append({"type": "fact", "content": clean_content})

        return extracted
