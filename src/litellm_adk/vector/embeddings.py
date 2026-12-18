"""Embedding abstractions and implementations."""

import hashlib
import math
from typing import List, Optional, Protocol, runtime_checkable
import litellm

from ..exceptions import VectorStoreError
from ..observability.logger import adk_logger


@runtime_checkable
class Embedder(Protocol):
    """Protocol for generating vector embeddings."""

    async def embed(self, text: str) -> List[float]:
        """Generate embedding vector for a single text."""
        ...

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embedding vectors for a batch of texts."""
        ...


class LiteLLMEmbedder:
    """Embedder using LiteLLM's embedding gateway.

    Routes embedding calls through the configured LiteLLM proxy so the same
    gateway handles both LLM and embedding traffic, enabling centralized
    routing, cost tracking, and fallback policies.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        custom_llm_provider: Optional[str] = None,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.custom_llm_provider = custom_llm_provider

    async def embed(self, text: str) -> List[float]:
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        try:
            # Ensure LiteLLM automatically drops parameters unsupported by downstream providers (e.g. Gemini)
            litellm.drop_params = True

            model_name = self.model
            kwargs: dict = {
                "input": texts,
                "encoding_format": "float",
                "drop_params": True,
            }

            if self.api_key:
                kwargs["api_key"] = self.api_key

            if self.base_url:
                clean_base = self.base_url.rstrip("/")
                kwargs["api_base"] = clean_base
                kwargs["base_url"] = clean_base

                # When routing through an OpenAI-compatible proxy (e.g. LiteLLM Proxy),
                # ensure LiteLLM forwards to the proxy endpoint rather than attempting
                # to initialize client-side SDK credentials (such as Google Cloud ADC for Vertex).
                if self.custom_llm_provider:
                    kwargs["custom_llm_provider"] = self.custom_llm_provider
                else:
                    if not model_name.startswith("openai/"):
                        model_name = f"openai/{model_name}"
                    kwargs["custom_llm_provider"] = "openai"
            elif self.custom_llm_provider:
                kwargs["custom_llm_provider"] = self.custom_llm_provider

            kwargs["model"] = model_name
            response = await litellm.aembedding(**kwargs)
            return [data["embedding"] for data in response.data]
        except Exception as e:
            adk_logger.error(f"Embedding generation failed: {e}")
            raise VectorStoreError(f"Embedding error: {str(e)}", operation="embed_batch") from e


class SimpleEmbedder:
    """Deterministic, zero-dependency lightweight embedder for tests and local development."""

    def __init__(self, dimensions: int = 64):
        self.dimensions = dimensions

    async def embed(self, text: str) -> List[float]:
        words = text.lower().split()
        vector = [0.0] * self.dimensions

        for word in words:
            clean_word = "".join(c for c in word if c.isalnum())
            if not clean_word:
                continue
            h = int(hashlib.md5(clean_word.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dimensions
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vector[idx] += sign

        # Normalize vector to unit length
        norm = math.sqrt(sum(x * x for x in vector))
        if norm > 0:
            vector = [x / norm for x in vector]

        return vector

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [await self.embed(t) for t in texts]
