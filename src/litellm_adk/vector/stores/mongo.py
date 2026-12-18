import os
import uuid
from typing import Any, Dict, List, Optional, Union

import litellm
from ...observability.logger import adk_logger
from ..base import VectorItem, VectorSearchResult, VectorStore


class MongoVectorStore(VectorStore):
    """MongoDB-based vector store implementation using Atlas Vector Search.

    Conforms to the unified ADK VectorStore protocol.
    Requires a MongoDB Atlas cluster with a vector search index configured.
    """

    def __init__(
        self,
        connection_string: Optional[str] = None,
        database_name: str = "adk_memory",
        collection_name: str = "vectors",
        index_name: str = "vector_index",
        embedding_model: str = "text-embedding-3-small",
        client: Optional[Any] = None,
        api_key: Optional[str] = None,
    ):
        conn_str = connection_string or os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
        try:
            from motor.motor_asyncio import AsyncIOMotorClient
            if client is not None:
                self.client = client
            else:
                if not conn_str:
                    raise ValueError("A valid 'connection_string' must be provided to MongoVectorStore.")
                self.client = AsyncIOMotorClient(conn_str)
            self.db = self.client[database_name]
            self.collection = self.db[collection_name]
            self.index_name = index_name
        except ImportError:
            raise ImportError("Motor not installed. Please run `pip install motor`.")

        self.database_name = database_name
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
        """Adds vector items to MongoDB and returns their IDs."""
        if not items:
            return []

        missing_indices = [i for i, item in enumerate(items) if not item.embedding]
        if missing_indices:
            texts = [items[i].text for i in missing_indices]
            embeddings = await self.embed_batch(texts)
            for idx, emb in zip(missing_indices, embeddings):
                items[idx].embedding = emb

        documents = []
        ids = []
        for item in items:
            meta = dict(item.metadata or {})
            doc = {
                "_id": item.id,
                "id": item.id,
                "text": item.text,
                "embedding": item.embedding,
                "metadata": meta,
                "namespace": item.namespace or "default",
            }
            documents.append(doc)
            ids.append(item.id)

        # Upsert documents into collection
        for doc in documents:
            await self.collection.replace_one({"_id": doc["_id"]}, doc, upsert=True)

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
        """Searches for items matching query_embedding using MongoDB Atlas Vector Search."""
        top_k = k if k is not None else top_k
        similarity_threshold = score_threshold if score_threshold is not None else similarity_threshold

        if query_embedding is None and query is not None:
            embedding_vector = await self.embed(query)
        elif isinstance(query_embedding, str):
            embedding_vector = await self.embed(query_embedding)
        elif isinstance(query_embedding, list):
            embedding_vector = query_embedding
        else:
            raise ValueError("Either 'query_embedding' or 'query' must be provided to search.")

        # Build Atlas Vector Search searchStage
        search_filter: Dict[str, Any] = dict(filter or {})
        if namespace:
            search_filter["namespace"] = namespace

        search_stage: Dict[str, Any] = {
            "index": self.index_name,
            "path": "embedding",
            "queryVector": embedding_vector,
            "numCandidates": max(top_k * 10, 20),
            "limit": top_k,
        }
        if search_filter:
            search_stage["filter"] = search_filter

        pipeline = [
            {"$vectorSearch": search_stage},
            {
                "$project": {
                    "_id": 1,
                    "id": 1,
                    "text": 1,
                    "metadata": 1,
                    "namespace": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]

        cursor = self.collection.aggregate(pipeline)
        raw_results = await cursor.to_list(length=top_k)

        results: List[VectorSearchResult] = []
        for r in raw_results:
            score = float(r.get("score", 0.0))
            if similarity_threshold is not None and score < similarity_threshold:
                continue

            item_id = str(r.get("id") or r.get("_id"))
            item = VectorItem(
                id=item_id,
                text=str(r.get("text", "")),
                metadata=r.get("metadata", {}) or {},
                namespace=r.get("namespace", "default"),
            )
            results.append(VectorSearchResult(item=item, score=score))

        return results

    async def get(self, id: str) -> Optional[VectorItem]:
        """Retrieves an item by ID."""
        doc = await self.collection.find_one({"$or": [{"_id": id}, {"id": id}]})
        if not doc:
            return None

        return VectorItem(
            id=str(doc.get("id") or doc.get("_id")),
            text=str(doc.get("text", "")),
            metadata=doc.get("metadata", {}) or {},
            namespace=doc.get("namespace", "default"),
        )

    async def delete(self, ids: List[str], namespace: Optional[str] = None) -> None:
        """Deletes items by ID."""
        if not ids:
            return

        delete_query: Dict[str, Any] = {"$or": [{"_id": {"$in": ids}}, {"id": {"$in": ids}}]}
        if namespace:
            delete_query["namespace"] = namespace

        await self.collection.delete_many(delete_query)
