"""Token usage, runtime metrics, and cost calculation abstractions."""

import time
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Token consumption data."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0


class RunMetrics(BaseModel):
    """Runtime execution metrics for an agent invocation."""

    latency: float = 0.0
    start_time: float = Field(default_factory=time.time)
    end_time: Optional[float] = None
    model_calls: int = 0
    tool_calls: int = 0

    def finish(self) -> None:
        self.end_time = time.time()
        self.latency = max(0.0, self.end_time - self.start_time)


class CostTracker:
    """Calculate cost only when LiteLLM has a rate for the requested model."""

    @classmethod
    def _litellm_cost(
        cls,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> Optional[float]:
        """Return cost from LiteLLM's model_cost table, or None if unavailable."""
        try:
            import litellm

            cost_map: Dict[str, Any] = litellm.model_cost  # type: ignore[attr-defined]

            # Try exact key first, then strip any provider prefix (e.g. "openai/gpt-4o" -> "gpt-4o")
            candidates = [model]
            if "/" in model:
                candidates.append(model.split("/", 1)[1])

            for candidate in candidates:
                entry = cost_map.get(candidate)
                if entry and isinstance(entry, dict):
                    input_rate: Optional[float] = entry.get("input_cost_per_token")
                    output_rate: Optional[float] = entry.get("output_cost_per_token")
                    if input_rate is not None and output_rate is not None:
                        return prompt_tokens * input_rate + completion_tokens * output_rate

        except Exception:
            pass

        return None

    @classmethod
    def calculate_cost(cls, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Return the LiteLLM rate-based cost; reject unknown models explicitly."""
        cost = cls._litellm_cost(model, prompt_tokens, completion_tokens)
        if cost is None:
            raise ValueError(
                f"No LiteLLM pricing data found for model '{model}'. "
                "Provide a custom pricing policy for this model."
            )
        return cost
