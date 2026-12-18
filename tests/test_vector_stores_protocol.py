import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from litellm_adk.vector.base import VectorItem, VectorSearchResult, VectorStore
from litellm_adk.vector.stores import (
    InMemoryVectorStore,
    ChromaVectorStore,
    MongoVectorStore,
    PostgresVectorStore,
    PostgresVectorStoreConfig,
)
import litellm_adk.vector as vec
import litellm_adk.memory.vector_store as memory_vec_base


def test_vector_store_protocol_conformance():
    """Verify all stores conform to the VectorStore runtime checkable protocol."""
    assert issubclass(InMemoryVectorStore, VectorStore)
    assert issubclass(PostgresVectorStore, VectorStore)
    assert issubclass(ChromaVectorStore, VectorStore)
    assert issubclass(MongoVectorStore, VectorStore)

    # In-memory instance check
    in_mem = InMemoryVectorStore()
    assert isinstance(in_mem, VectorStore)


def test_vector_package_exports():
    """Verify litellm_adk.vector re-exports all stores and VectorStore protocol."""
    assert vec.PostgresVectorStore is PostgresVectorStore
    assert vec.PostgresVectorStoreConfig is PostgresVectorStoreConfig
    assert vec.ChromaVectorStore is ChromaVectorStore
    assert vec.MongoVectorStore is MongoVectorStore
    assert vec.InMemoryVectorStore is InMemoryVectorStore
    assert vec.VectorStore is VectorStore
    assert memory_vec_base.VectorStore is VectorStore


@pytest.mark.asyncio
async def test_chroma_vector_store_interface():
    """Test ChromaVectorStore implementation with mocked client."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection

    with patch.dict("sys.modules", {"chromadb": MagicMock()}):
        store = ChromaVectorStore(
            collection_name="test_col",
            client=mock_client,
            embedding_model="test-emb",
        )
        store.embed_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

        # Test add()
        items = [VectorItem(id="item-1", text="Sample doc", metadata={"author": "alice"}, namespace="ns1")]
        added_ids = await store.add(items)
        assert added_ids == ["item-1"]
        mock_collection.add.assert_called_once()
        call_kwargs = mock_collection.add.call_args[1]
        assert call_kwargs["ids"] == ["item-1"]
        assert call_kwargs["documents"] == ["Sample doc"]
        assert call_kwargs["embeddings"] == [[0.1, 0.2, 0.3]]
        assert call_kwargs["metadatas"] == [{"author": "alice", "_namespace": "ns1"}]

        # Test search()
        mock_collection.query.return_value = {
            "ids": [["item-1"]],
            "documents": [["Sample doc"]],
            "metadatas": [[{"author": "alice", "_namespace": "ns1"}]],
            "distances": [[0.15]],
        }
        results = await store.search(query_embedding=[0.1, 0.2, 0.3], top_k=2)
        assert len(results) == 1
        assert isinstance(results[0], VectorSearchResult)
        assert results[0].item.id == "item-1"
        assert results[0].text == "Sample doc"
        assert results[0].metadata == {"author": "alice"}
        assert results[0].score == pytest.approx(0.85, 0.01)

        # Test get()
        mock_collection.get.return_value = {
            "ids": ["item-1"],
            "documents": ["Sample doc"],
            "metadatas": [{"author": "alice", "_namespace": "ns1"}],
        }
        item = await store.get("item-1")
        assert item is not None
        assert item.id == "item-1"
        assert item.text == "Sample doc"
        assert item.namespace == "ns1"

        # Test delete()
        await store.delete(["item-1"], namespace="ns1")
        mock_collection.delete.assert_called_once_with(ids=["item-1"], where={"_namespace": "ns1"})


@pytest.mark.asyncio
async def test_mongo_vector_store_interface():
    """Test MongoVectorStore implementation with mocked client."""
    mock_client = MagicMock()
    mock_db = MagicMock()
    mock_collection = MagicMock()
    mock_client.__getitem__.return_value = mock_db
    mock_db.__getitem__.return_value = mock_collection

    with patch.dict("sys.modules", {"motor.motor_asyncio": MagicMock()}):
        store = MongoVectorStore(
            connection_string="mongodb://dummy",
            client=mock_client,
            embedding_model="test-emb",
        )
        store.embed_batch = AsyncMock(return_value=[[0.4, 0.5, 0.6]])

        # Test add()
        mock_collection.replace_one = AsyncMock()
        items = [VectorItem(id="mongo-1", text="Mongo fact", metadata={"source": "api"}, namespace="teamA")]
        added_ids = await store.add(items)
        assert added_ids == ["mongo-1"]
        mock_collection.replace_one.assert_awaited_once()
        call_doc = mock_collection.replace_one.call_args[0][1]
        assert call_doc["id"] == "mongo-1"
        assert call_doc["text"] == "Mongo fact"
        assert call_doc["namespace"] == "teamA"

        # Test search()
        mock_cursor = MagicMock()
        mock_cursor.to_list = AsyncMock(return_value=[
            {
                "id": "mongo-1",
                "text": "Mongo fact",
                "metadata": {"source": "api"},
                "namespace": "teamA",
                "score": 0.95,
            }
        ])
        mock_collection.aggregate.return_value = mock_cursor

        results = await store.search(query_embedding=[0.4, 0.5, 0.6], top_k=5)
        assert len(results) == 1
        assert isinstance(results[0], VectorSearchResult)
        assert results[0].item.id == "mongo-1"
        assert results[0].text == "Mongo fact"
        assert results[0].score == 0.95

        # Test get()
        mock_collection.find_one = AsyncMock(return_value={
            "id": "mongo-1",
            "text": "Mongo fact",
            "metadata": {"source": "api"},
            "namespace": "teamA",
        })
        item = await store.get("mongo-1")
        assert item is not None
        assert item.id == "mongo-1"
        assert item.metadata == {"source": "api"}

        # Test delete()
        mock_collection.delete_many = AsyncMock()
        await store.delete(["mongo-1"], namespace="teamA")
        mock_collection.delete_many.assert_awaited_once()
