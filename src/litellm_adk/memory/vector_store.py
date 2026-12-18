"""Backward-compatibility shim for VectorStore protocol.

All vector database implementations and the primary VectorStore interface
are consolidated under `litellm_adk.vector`.
"""

from ..vector.base import VectorItem, VectorSearchResult, VectorStore

__all__ = ["VectorStore", "VectorItem", "VectorSearchResult"]
