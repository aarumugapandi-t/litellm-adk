import pytest
from litellm_adk.memory.sanitizer import MemorySanitizer
from litellm_adk.memory.long_term import LongTermMemory, InMemoryStore


def test_sanitize_api_keys_and_tokens():
    text = "Use this key sk-abcdef12345678901234567890 and aws AKIAIOSFODNN7EXAMPLE to connect"
    sanitized, redactions = MemorySanitizer.sanitize_text(text)
    assert "[REDACTED_OPENAI_API_KEY]" in sanitized
    assert "[REDACTED_AWS_ACCESS_KEY]" in sanitized
    assert "sk-abcdef12345678901234567890" not in sanitized
    assert "AKIAIOSFODNN7EXAMPLE" not in sanitized
    assert "OPENAI_API_KEY" in redactions
    assert "AWS_ACCESS_KEY" in redactions


def test_sanitize_generic_credentials():
    text = "Database config: api_key=SuperSecretPassword123! and password=VerySecretValue99"
    sanitized, redactions = MemorySanitizer.sanitize_text(text)
    assert "api_key=[REDACTED_CREDENTIAL]" in sanitized
    assert "password=[REDACTED_CREDENTIAL]" in sanitized
    assert "SuperSecretPassword123!" not in sanitized
    assert "VerySecretValue99" not in sanitized
    assert "GENERIC_CREDENTIAL" in redactions


def test_sanitize_pii():
    text = "User contact is john.doe@example.com and ssn is 123-45-6789"
    sanitized, redactions = MemorySanitizer.sanitize_text(text)
    assert "[REDACTED_EMAIL]" in sanitized
    assert "[REDACTED_SSN]" in sanitized
    assert "john.doe@example.com" not in sanitized
    assert "123-45-6789" not in sanitized


@pytest.mark.asyncio
async def test_long_term_memory_ingestion_sanitization():
    mem = LongTermMemory()
    await mem.add_profile_attribute(
        user_id="user_123",
        key="api_token",
        value="My token is sk-ant-12345678901234567890abcdef",
    )
    profile = await mem.get_profile(user_id="user_123")
    val = profile.get("api_token")
    assert "[REDACTED_ANTHROPIC_API_KEY]" in val
    assert "sk-ant-" not in val


@pytest.mark.asyncio
async def test_episodic_memory_ingestion_sanitization():
    mem = LongTermMemory()
    await mem.add_episodic_memory(
        user_id="user_123",
        content="Customer password was password=DatabaseSecretPass123",
    )
    # Check item in fallback in-memory store
    store = mem.store
    assert isinstance(store, InMemoryStore)
    items = list(store._store.values())
    assert len(items) == 1
    stored_text = items[0]["value"]
    assert "password=[REDACTED_CREDENTIAL]" in stored_text
    assert "DatabaseSecretPass123" not in stored_text
