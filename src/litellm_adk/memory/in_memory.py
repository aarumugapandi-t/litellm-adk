import asyncio
from typing import List, Dict, Any
from .base import BaseMemory

class InMemoryMemory(BaseMemory):
    """
    Standard in-memory store for conversation history.
    Updated to async for interface consistency with atomic replace and concurrency safety.
    """
    def __init__(self):
        self._storage: Dict[str, List[Dict[str, Any]]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    def _get_lock(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._locks:
            self._locks[session_id] = asyncio.Lock()
        return self._locks[session_id]

    async def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        async with self._get_lock(session_id):
            return self._storage.get(session_id, []).copy()

    async def add_message(self, session_id: str, message: Dict[str, Any]):
        async with self._get_lock(session_id):
            if session_id not in self._storage:
                self._storage[session_id] = []
            self._storage[session_id].append(message)

    async def add_messages(self, session_id: str, messages: List[Dict[str, Any]]):
        async with self._get_lock(session_id):
            if session_id not in self._storage:
                self._storage[session_id] = []
            self._storage[session_id].extend(messages)

    async def replace_messages(self, session_id: str, messages: List[Dict[str, Any]]) -> None:
        """Atomically replaces all messages for a session under session lock."""
        async with self._get_lock(session_id):
            self._storage[session_id] = [dict(m) for m in messages]

    async def clear(self, session_id: str):
        async with self._get_lock(session_id):
            if session_id in self._storage:
                self._storage[session_id] = []
            if session_id in self._metadata:
                self._metadata[session_id] = {}

    async def get_session_metadata(self, session_id: str) -> Dict[str, Any]:
        async with self._get_lock(session_id):
            return self._metadata.get(session_id, {}).copy()

    async def save_session_metadata(self, session_id: str, metadata: Dict[str, Any]):
        async with self._get_lock(session_id):
            self._metadata[session_id] = metadata.copy()

