import os
import uuid
from typing import Any, Dict, List, Optional, Union

import litellm
from ...observability.logger import adk_logger
from ..base import VectorItem, VectorSearchResult, VectorStore


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store implementation.

    Conforms to the unified ADK VectorStore protocol with embedding generation.
    """

    def __init__(
        self,
        collection_name: str = "adk_memory",
        embedding_model: str = "text-embedding-3-small",
        persist_path: str = "./chroma_db",
        client: Optional[Any] = None,
        api_key: Optional[str] = None,
    ):
        try:
            import chromadb  # type: ignore
            if client is not None:
                self.client = client
            else:
                self.client = chromadb.PersistentClient(path=persist_path)
            self.collection = self.client.get_or_create_collection(name=collection_name)
        except ImportError:
            raise ImportError("ChromaDB not installed. Please run `pip install chromadb`.")

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.api_key = api_key or os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")

    # -------------------------------------------------------------------------
    # Embedder Protocol Implementation
    # -------------------------------------------------------------------------

    async def embed(self, text: str) -> List[float]:
        """Generate embedding vector for a single text."""
        embeddings = await self.embed_batch([text])
        return embeddings[0]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using LiteLLM."""
        kwargs: Dict[str, Any] = {
            "model": self.embedding_model,
            "input": texts,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key

        response = await litellm.aembedding(**kwargs)
        return [d["embedding"] for d in response["data"]]

    # -------------------------------------------------------------------------
    # VectorStore Protocol Implementation
    # -------------------------------------------------------------------------

    async def add(self, items: List[VectorItem]) -> List[str]:
        """Adds vector items to ChromaDB and returns their IDs."""
        if not items:
            return []

        missing_indices = [i for i, item in enumerate(items) if not item.embedding]
        if missing_indices:
            texts = [items[i].text for i in missing_indices]
            embeddings = await self.embed_batch(texts)
            for idx, emb in zip(missing_indices, embeddings):
                items[idx].embedding = emb

        ids = [item.id for item in items]
        documents = [item.text for item in items]
        embeddings = [item.embedding for item in items]
        metadatas = []
        for item in items:
            meta = dict(item.metadata or {})
            if item.namespace:
                meta["_namespace"] = item.namespace
            # Chroma requires metadata values to be str, int, float, or bool
            cleaned_meta = {
                k: v if isinstance(v, (str, int, float, bool)) else str(v)
                for k, v in meta.items()
            }
            metadatas.append(cleaned_meta)

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return ids

    async def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        namespace: str = "default",
    ) -> List[str]:
        """Convenience method to index raw texts with optional metadata and IDs."""
        if not ids:
            ids = [str(uuid.uuid4()) for _ in texts]
        if not metadatas:
            metadatas = [{} for _ in texts]

        items = [
            VectorItem(id=item_id, text=text, metadata=meta, namespace=namespace)
            for text, meta, item_id in zip(texts, metadatas, ids)
        ]
        return await self.add(items)

    async def add_documents(
        self,
        documents: List[Union[str, VectorItem, Dict[str, Any]]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        namespace: str = "default",
    ) -> List[str]:
        """Convenience method matching docs snippet: await vector_store.add_documents([...])"""
        items: List[VectorItem] = []
        for i, doc in enumerate(documents):
            if isinstance(doc, VectorItem):
                items.append(doc)
            elif isinstance(doc, str):
                meta = metadatas[i] if metadatas and i < len(metadatas) else {}
                items.append(VectorItem(text=doc, metadata=meta, namespace=namespace))
            elif isinstance(doc, dict):
                text = doc.get("text") or doc.get("content", "")
                emb = doc.get("embedding")
                meta = doc.get("metadata", {})
                items.append(VectorItem(text=text, embedding=emb, metadata=meta, namespace=namespace))
        return await self.add(items)

    async def search(
        self,
        query_embedding: Optional[Union[List[float], str]] = None,
        top_k: int = 4,
        similarity_threshold: Optional[float] = None,
        namespace: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        # Legacy parameter aliases
        query: Optional[str] = None,
        k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[VectorSearchResult]:
        """Searches for items matching query_embedding or string query."""
        top_k = k if k is not None else top_k
        similarity_threshold = score_threshold if score_threshold is not None else similarity_threshold

        # Handle string query passed as first positional arg or query keyword
        if query_embedding is None and query is not None:
            embedding_vector = await self.embed(query)
        elif isinstance(query_embedding, str):
            embedding_vector = await self.embed(query_embedding)
        elif isinstance(query_embedding, list):
            embedding_vector = query_embedding
        else:
            raise ValueError("Either 'query_embedding' or 'query' must be provided to search.")

        # Build where clause
        where_filter = dict(filter or {})
        if namespace:
            where_filter["_namespace"] = namespace

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [embedding_vector],
            "n_results": top_k,
        }
        if where_filter:
            if len(where_filter) == 1:
                query_kwargs["where"] = where_filter
            else:
                query_kwargs["where"] = {"$and": [{k: v} for k, v in where_filter.items()]}

        raw_results = self.collection.query(**query_kwargs)

        parsed_results: List[VectorSearchResult] = []
        if raw_results and raw_results.get("ids") and raw_results["ids"]:
            count = len(raw_results["ids"][0])
            for i in range(count):
                dist = raw_results["distances"][0][i] if raw_results.get("distances") else 0.0
                # Chroma returns cosine distance; convert to similarity score 1 - distance
                score = max(0.0, 1.0 - float(dist)) if dist is not None else 1.0

                if similarity_threshold is not None and score < similarity_threshold:
                    continue

                meta = dict(raw_results["metadatas"][0][i] if raw_results.get("metadatas") else {})
                item_namespace = meta.pop("_namespace", "default")
                item = VectorItem(
                    id=str(raw_results["ids"][0][i]),
                    text=str(raw_results["documents"][0][i]),
                    metadata=meta,
                    namespace=item_namespace,
                )
                parsed_results.append(VectorSearchResult(item=item, score=score))

        return parsed_results

    async def get(self, id: str) -> Optional[VectorItem]:
        """Retrieves an item by ID."""
        raw = self.collection.get(ids=[id])
        if not raw or not raw.get("ids") or len(raw["ids"]) == 0:
            return None

        meta = dict(raw["metadatas"][0] if raw.get("metadatas") else {})
        item_namespace = meta.pop("_namespace", "default")
        return VectorItem(
            id=str(raw["ids"][0]),
            text=str(raw["documents"][0]),
            metadata=meta,
            namespace=item_namespace,
        )

    async def delete(self, ids: List[str], namespace: Optional[str] = None) -> None:
        """Deletes items by ID."""
        if not ids:
            return
        delete_kwargs: Dict[str, Any] = {"ids": ids}
        if namespace:
            delete_kwargs["where"] = {"_namespace": namespace}
        self.collection.delete(**delete_kwargs)
