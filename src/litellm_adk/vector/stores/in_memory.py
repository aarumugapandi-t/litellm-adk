"""Pure Python in-memory vector store with cosine similarity."""

import heapq
import math
from typing import Any, Dict, List, Optional, Union

from ..base import VectorItem, VectorSearchResult, VectorStore


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Computes cosine similarity between two float vectors."""
    if not vec_a or not vec_b or len(vec_a) != vec_b.__len__():
        return 0.0

    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    return dot_product / (norm_a * norm_b)


class InMemoryVectorStore:
    """In-memory vector store requiring zero external database dependencies."""

    def __init__(self, embedder: Optional[Any] = None):
        self._items: Dict[str, VectorItem] = {}
        self._unit_embeddings: Dict[str, List[float]] = {}
        self.embedder = embedder

    async def add(self, items: List[VectorItem]) -> List[str]:
        """Stores vector items in memory."""
        ids = []
        for item in items:
            self._items[item.id] = item
            embedding = item.embedding or []
            norm = math.sqrt(sum(value * value for value in embedding))
            self._unit_embeddings[item.id] = (
                [value / norm for value in embedding] if norm else []
            )
            ids.append(item.id)
        return ids

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        similarity_threshold: Optional[float] = None,
        namespace: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[VectorSearchResult]:
        """Performs cosine similarity search across indexed vectors.

        Uses ``heapq.nlargest`` to avoid sorting the full candidate list;
        complexity is O(n log k) instead of O(n log n).
        """
        if top_k <= 0:
            return []

        # Normalize the query once; stored vectors are normalized at insertion.
        query_norm = math.sqrt(sum(q * q for q in query_embedding))
        if query_norm == 0.0:
            return []
        normalized_query = [q / query_norm for q in query_embedding]

        # Keep only the current top-k results to bound temporary memory by k.
        best: List[tuple] = []
        sequence = 0

        for item in self._items.values():
            if namespace and item.namespace != namespace:
                continue

            if filter:
                if not all(item.metadata.get(k) == v for k, v in filter.items()):
                    continue

            embedding = item.embedding
            if not embedding:
                continue
            if len(embedding) != len(normalized_query):
                continue

            unit_embedding = self._unit_embeddings.get(item.id, [])
            if not unit_embedding:
                continue
            score = sum(a * b for a, b in zip(normalized_query, unit_embedding))

            if similarity_threshold is not None and score < similarity_threshold:
                continue

            result = VectorSearchResult(item=item, score=score)
            entry = (score, sequence, result)
            sequence += 1
            if len(best) < top_k:
                heapq.heappush(best, entry)
            elif entry > best[0]:
                heapq.heapreplace(best, entry)

        return [entry[2] for entry in sorted(best, reverse=True)]

    async def delete(self, ids: List[str], namespace: Optional[str] = None) -> None:
        """Deletes items by ID."""
        for item_id in ids:
            if item_id in self._items:
                if namespace and self._items[item_id].namespace != namespace:
                    continue
                del self._items[item_id]
                self._unit_embeddings.pop(item_id, None)

    async def get(self, id: str) -> Optional[VectorItem]:
        """Retrieves a single vector item by ID."""
        return self._items.get(id)

    async def add_texts(
        self,
        texts: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        namespace: str = "default",
    ) -> List[str]:
        """Convenience method to index raw texts with embeddings."""
        items = []
        for i, text in enumerate(texts):
            emb = embeddings[i] if embeddings and i < len(embeddings) else None
            meta = metadatas[i] if metadatas and i < len(metadatas) else {}
            item_id = ids[i] if ids and i < len(ids) else None

            if item_id:
                item = VectorItem(id=item_id, text=text, embedding=emb, metadata=meta, namespace=namespace)
            else:
                item = VectorItem(text=text, embedding=emb, metadata=meta, namespace=namespace)
            items.append(item)

        return await self.add(items)

    async def add_documents(
        self,
        documents: List[Union[str, VectorItem, Dict[str, Any]]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        namespace: str = "default",
    ) -> List[str]:
        """Convenience method matching docs snippet: await vector_store.add_documents([...])"""
        from ..embeddings import SimpleEmbedder

        items: List[VectorItem] = []
        texts_to_embed: List[str] = []
        indices_to_embed: List[int] = []

        for i, doc in enumerate(documents):
            if isinstance(doc, VectorItem):
                items.append(doc)
            elif isinstance(doc, str):
                meta = metadatas[i] if metadatas and i < len(metadatas) else {}
                item = VectorItem(text=doc, metadata=meta, namespace=namespace)
                items.append(item)
                texts_to_embed.append(doc)
                indices_to_embed.append(i)
            elif isinstance(doc, dict):
                text = doc.get("text") or doc.get("content", "")
                emb = doc.get("embedding")
                meta = doc.get("metadata", {})
                item = VectorItem(text=text, embedding=emb, metadata=meta, namespace=namespace)
                items.append(item)
                if not emb:
                    texts_to_embed.append(text)
                    indices_to_embed.append(i)

        if texts_to_embed:
            embedder = self.embedder or SimpleEmbedder()
            try:
                embeddings = await embedder.embed_batch(texts_to_embed)
                for idx, emb in zip(indices_to_embed, embeddings):
                    items[idx].embedding = emb
            except Exception:
                pass

        return await self.add(items)

    async def embed(self, text: str) -> List[float]:
        """Embed a single text using configured or default embedder."""
        from ..embeddings import SimpleEmbedder
        embedder = self.embedder or SimpleEmbedder()
        return await embedder.embed(text)

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts using configured or default embedder."""
        from ..embeddings import SimpleEmbedder
        embedder = self.embedder or SimpleEmbedder()
        return await embedder.embed_batch(texts)
