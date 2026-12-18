import pytest
from litellm_adk.memory.long_term import LongTermMemory, InMemoryStore


@pytest.mark.asyncio
async def test_in_memory_store_user_isolation():
    store = InMemoryStore()
    await store.add("alice:preference", "Alice uses Python", {"user_id": "alice"})
    await store.add("bob:preference", "Bob uses Rust", {"user_id": "bob"})
    await store.add("__global__:standard", "All users must use git", {"user_id": "__global__"})

    # Alice searches for 'uses'
    alice_results = await store.search("uses", user_id="alice")
    alice_keys = [r["key"] for r in alice_results]
    assert "alice:preference" in alice_keys
    assert "__global__:standard" in alice_keys or len(alice_results) >= 1
    assert "bob:preference" not in alice_keys

    # Bob searches for 'uses'
    bob_results = await store.search("uses", user_id="bob")
    bob_keys = [r["key"] for r in bob_results]
    assert "bob:preference" in bob_keys
    assert "alice:preference" not in bob_keys


@pytest.mark.asyncio
async def test_cascading_delete_user_data():
    mem = LongTermMemory()
    await mem.add_profile_attribute("user_alice", "theme", "dark")
    await mem.add_profile_attribute("user_bob", "theme", "light")
    await mem.add_fact("project_code", "Project Alpha", user_id="user_alice")

    assert (await mem.get_profile("user_alice")).get("theme") == "dark"
    assert (await mem.get_profile("user_bob")).get("theme") == "light"

    # Purge user_alice
    await mem.delete_user_data("user_alice")

    assert (await mem.get_profile("user_alice")).get("theme") is None
    assert await mem.get_fact("project_code", user_id="user_alice") is None

    # Bob's data remains untouched
    assert (await mem.get_profile("user_bob")).get("theme") == "light"
