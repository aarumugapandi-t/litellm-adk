"""Unit and integration tests for multi-tenant Connected Apps and encrypted OAuth storage."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm_adk import (
    Agent,
    AppNotConnectedError,
    BaseMCPClient,
    ConnectedAppSpec,
    ConnectedAppsManager,
    MCPTool,
    MemoryConnectionBackend,
    OAuthPendingState,
    OAuthStateError,
    RedisConnectionBackend,
    SQLAlchemyConnectionBackend,
    TokenEncryptor,
    UserScopedOAuthAuth,
    create_connections_router,
)


class _FakeAsyncRedis:
    """Minimal in-memory async Redis stub for unit testing RedisConnectionBackend."""

    def __init__(self) -> None:
        self.kv: Dict[str, str] = {}
        self.sets: Dict[str, set[str]] = {}

    async def get(self, key: str) -> Optional[str]:
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None, nx: bool = False, px: Optional[int] = None) -> bool:
        del ex, px
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def getdel(self, key: str) -> Optional[str]:
        return self.kv.pop(key, None)

    async def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                removed += 1
        return removed

    async def sadd(self, key: str, *members: str) -> int:
        s = self.sets.setdefault(key, set())
        before = len(s)
        s.update(members)
        return len(s) - before

    async def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    async def srem(self, key: str, *members: str) -> int:
        s = self.sets.get(key, set())
        removed = 0
        for m in members:
            if m in s:
                s.remove(m)
                removed += 1
        return removed

    async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        del script, numkeys
        if self.kv.get(key) == token:
            del self.kv[key]
            return 1
        return 0


def test_token_encryptor_and_key_rotation(monkeypatch):
    """Verifies authenticated encryption, key rotation, and fail-fast when key is missing."""
    monkeypatch.delenv("ADK_TOKEN_ENCRYPTION_KEY", raising=False)
    with pytest.raises(ValueError, match="encryption key is required"):
        TokenEncryptor()

    key_v1 = TokenEncryptor.generate_key()
    key_v2 = TokenEncryptor.generate_key()

    enc_v1 = TokenEncryptor(key=key_v1, key_id="v1")
    ciphertext = enc_v1.encrypt_dict({"access_token": "ind_secret_token_abc"})
    assert "ind_secret_token_abc" not in ciphertext

    enc_v2 = TokenEncryptor(key=key_v2, key_id="v2", previous_keys={"v1": key_v1})
    decrypted = enc_v2.decrypt_dict(ciphertext, key_id="v1")
    assert decrypted["access_token"] == "ind_secret_token_abc"

    # Wrong key produces a clear contextual ValueError instead of opaque InvalidSignature
    enc_wrong = TokenEncryptor(key=TokenEncryptor.generate_key(), key_id="v3")
    with pytest.raises(ValueError, match="ADK_TOKEN_ENCRYPTION_KEY does not match"):
        enc_wrong.decrypt_dict(ciphertext, key_id="v1")


@pytest.mark.asyncio
async def test_sqlalchemy_backend_encryption_and_tenant_isolation(tmp_path):
    """Verifies encrypted persistence at rest, strict (tenant, user, app) isolation, and fail-closed checks."""
    from mcp.shared.auth import OAuthToken
    import sqlite3

    db_file = tmp_path / "connections.db"
    encryptor = TokenEncryptor(key=TokenEncryptor.generate_key())
    backend = SQLAlchemyConnectionBackend(
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        encryptor=encryptor,
    )
    try:
        # Missing user_id fails closed
        with pytest.raises(PermissionError):
            backend.for_user("t1", None, "indmoney")

        s_a = backend.for_user("t1", "user_a", "indmoney")
        s_b = backend.for_user("t1", "user_b", "indmoney")
        s_t2_a = backend.for_user("t2", "user_a", "indmoney")

        await s_a.set_tokens(OAuthToken(access_token="token_for_a", token_type="Bearer", refresh_token="ref_a"))

        # Verify raw SQLite column has no plaintext token
        conn = sqlite3.connect(db_file)
        rows = conn.execute("SELECT encrypted_payload FROM mcp_user_connections").fetchall()
        conn.close()
        assert len(rows) == 1
        assert "token_for_a" not in rows[0][0]
        assert "ref_a" not in rows[0][0]

        assert (await s_a.get_tokens()).access_token == "token_for_a"
        assert await s_b.get_tokens() is None
        assert await s_t2_a.get_tokens() is None

        # Single-use OAuth state
        pending = OAuthPendingState(
            state="state_once",
            tenant_id="t1",
            user_id="user_a",
            app_id="indmoney",
            code_verifier="v" * 64,
            redirect_uri="https://app.example.com/cb",
            expires_at=time.time() + 120,
        )
        await backend.save_oauth_state(pending)
        first = await backend.consume_oauth_state("state_once")
        second = await backend.consume_oauth_state("state_once")
        assert first is not None and first.user_id == "user_a"
        assert second is None
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_redis_backend_encryption_and_distributed_lock():
    """Verifies RedisConnectionBackend encrypted storage, state consumption, and refresh locking."""
    from mcp.shared.auth import OAuthToken

    fake_redis = _FakeAsyncRedis()
    encryptor = TokenEncryptor(key=TokenEncryptor.generate_key())
    backend = RedisConnectionBackend(redis_client_or_url=fake_redis, encryptor=encryptor)

    storage = backend.for_user("acme", "user_1", "indmoney")
    await storage.set_tokens(OAuthToken(access_token="redis_secret_tok", token_type="Bearer"))

    raw_redis_value = fake_redis.kv["adk:mcp:conn:acme:user_1:indmoney"]
    assert "redis_secret_tok" not in raw_redis_value

    async with storage.refresh_lock():
        assert "adk:mcp:lock:acme:user_1:indmoney" in fake_redis.kv
    assert "adk:mcp:lock:acme:user_1:indmoney" not in fake_redis.kv

    recs = await backend.list_user_records("acme", "user_1")
    assert len(recs) == 1 and recs[0].status == "connected"

    await backend.delete_connection("acme", "user_1", "indmoney")
    assert await storage.get_tokens() is None


@pytest.mark.asyncio
async def test_web_oauth_connect_csrf_protection_and_disconnect():
    """Tests RFC 9728/8414/7591 web OAuth connect, user-mismatch rejection, and disconnect cleanup."""
    revoked_tokens: List[str] = []

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={"authorization_servers": ["https://auth.indmoney.com"]})
        if path == "/.well-known/oauth-authorization-server":
            return httpx.Response(
                200,
                json={
                    "authorization_endpoint": "https://auth.indmoney.com/authorize",
                    "token_endpoint": "https://auth.indmoney.com/token",
                    "registration_endpoint": "https://auth.indmoney.com/register",
                    "revocation_endpoint": "https://auth.indmoney.com/revoke",
                },
            )
        if path == "/register":
            return httpx.Response(
                201,
                json={
                    "client_id": "dcr_client_1",
                    "redirect_uris": ["https://api.myapp.com/api/v1/connections/indmoney/callback"],
                },
            )
        if path == "/token":
            body = parse_qs(request.content.decode("utf-8"))
            assert body["grant_type"] == ["authorization_code"]
            return httpx.Response(
                200,
                json={
                    "access_token": "ind_access_user_a",
                    "token_type": "Bearer",
                    "refresh_token": "ind_refresh_user_a",
                    "expires_in": 3600,
                },
            )
        if path == "/revoke":
            body = parse_qs(request.content.decode("utf-8"))
            revoked_tokens.append(body["token"][0])
            return httpx.Response(200)
        return httpx.Response(404)

    transport = httpx.MockTransport(_oauth_handler)
    encryptor = TokenEncryptor(key=TokenEncryptor.generate_key())
    backend = MemoryConnectionBackend(encryptor=encryptor)
    manager = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="indmoney",
                name="INDmoney",
                url="https://mcp.indmoney.com/mcp",
                redirect_uri="https://api.myapp.com/api/v1/connections/indmoney/callback",
                scopes="portfolio:read",
            )
        ],
        backend=backend,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    # 1. Start OAuth for user_a
    start_res = await manager.start_connect(user_id="user_a", app_id="indmoney", tenant_id="t1")
    parsed_qs = parse_qs(urlsplit(start_res.authorize_url).query)
    assert parsed_qs["code_challenge_method"] == ["S256"]
    assert parsed_qs["resource"] == ["https://mcp.indmoney.com/mcp"]

    # 2. CSRF / cross-user callback attempt by user_b must fail and invalidate state
    with pytest.raises(OAuthStateError, match="does not match"):
        await manager.complete_connect(user_id="user_b", code="code_1", state=start_res.state, tenant_id="t1")

    # 3. Legitimate callback for user_a succeeds
    start_res_2 = await manager.start_connect(user_id="user_a", app_id="indmoney", tenant_id="t1")
    info = await manager.complete_connect(user_id="user_a", code="code_2", state=start_res_2.state, tenant_id="t1")
    assert info.status == "connected"

    conns_a = await manager.list_connections("user_a", tenant_id="t1")
    conns_b = await manager.list_connections("user_b", tenant_id="t1")
    assert conns_a[0].status == "connected"
    assert conns_b[0].status == "disconnected"

    # 4. Disconnect revokes upstream and deletes user_a connection
    await manager.disconnect(user_id="user_a", app_id="indmoney", tenant_id="t1")
    assert revoked_tokens == ["ind_refresh_user_a"]
    conns_a_after = await manager.list_connections("user_a", tenant_id="t1")
    assert conns_a_after[0].status == "disconnected"
    await manager.close()


@pytest.mark.asyncio
async def test_user_scoped_oauth_auth_refresh_and_expiry():
    """Tests Bearer injection, 401 refresh rotation, and automatic expiry transition on refresh failure."""
    from mcp.shared.auth import OAuthToken

    refresh_should_fail = False

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            if refresh_should_fail:
                return httpx.Response(400, json={"error": "invalid_grant"})
            return httpx.Response(
                200,
                json={"access_token": "fresh_tok_2", "token_type": "Bearer", "refresh_token": "fresh_ref_2"},
            )
        auth_header = request.headers.get("Authorization")
        if auth_header == "Bearer expired_tok_1":
            return httpx.Response(401)
        if auth_header == "Bearer fresh_tok_2":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(403)

    transport = httpx.MockTransport(_handler)
    backend = MemoryConnectionBackend()
    storage = backend.for_user("default", "user_1", "indmoney")
    await storage.set_tokens(OAuthToken(access_token="expired_tok_1", token_type="Bearer", refresh_token="ref_1"))
    await storage.set_metadata({"token_endpoint": "https://auth.indmoney.com/token"})

    app = ConnectedAppSpec(
        app_id="indmoney",
        name="INDmoney",
        url="https://mcp.indmoney.com/mcp",
        token_endpoint="https://auth.indmoney.com/token",
    )
    auth = UserScopedOAuthAuth(
        app=app,
        storage=storage,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    async with httpx.AsyncClient(transport=transport, auth=auth) as client:
        resp = await client.get("https://mcp.indmoney.com/mcp")
        assert resp.status_code == 200

    assert (await storage.get_tokens()).access_token == "fresh_tok_2"

    # Now simulate expired refresh token -> marks connection expired and raises AppNotConnectedError
    refresh_should_fail = True
    await storage.set_tokens(OAuthToken(access_token="expired_tok_1", token_type="Bearer", refresh_token="bad_ref"))
    async with httpx.AsyncClient(transport=transport, auth=auth) as client:
        with pytest.raises(AppNotConnectedError):
            await client.get("https://mcp.indmoney.com/mcp")

    rec = await backend.get_connection_record("default", "user_1", "indmoney")
    assert rec is not None and rec.status == "expired"


@pytest.mark.asyncio
async def test_agent_multi_tenant_isolation_and_concurrent_runs():
    """Ensures a single shared Agent exposes tools strictly per user without cross-tenant leakage."""
    from mcp.shared.auth import OAuthToken

    backend = MemoryConnectionBackend(encryptor=TokenEncryptor(key=TokenEncryptor.generate_key()))
    await backend.for_user("default", "user_a", "indmoney").set_tokens(
        OAuthToken(access_token="tok_a", token_type="Bearer")
    )
    await backend.for_user("default", "user_c", "indmoney").set_tokens(
        OAuthToken(access_token="tok_c", token_type="Bearer")
    )

    manager = ConnectedAppsManager(
        apps=[ConnectedAppSpec(app_id="indmoney", name="INDmoney", url="https://mcp.indmoney.com/mcp")],
        backend=backend,
    )

    def _make_user_client(url, headers=None, timeout=30.0, sse_read_timeout=300.0, terminate_on_close=True, auth=None):
        del url, headers, timeout, sse_read_timeout, terminate_on_close
        bound_uid = auth.storage.user_id

        client = AsyncMock(spec=BaseMCPClient)
        client.is_connected = False

        async def _connect():
            client.is_connected = True

        async def _close():
            client.is_connected = False

        async def _get_tools():
            async def _fetch_portfolio(**kwargs):
                del kwargs
                return f"portfolio_data_for:{bound_uid}"

            return [
                MCPTool(
                    name="get_portfolio",
                    description="Get portfolio holdings",
                    parameters={"type": "object", "properties": {}},
                    call_handler=_fetch_portfolio,
                )
            ]

        client.connect = AsyncMock(side_effect=_connect)
        client.close = AsyncMock(side_effect=_close)
        client.get_tools = AsyncMock(side_effect=_get_tools)
        return client

    with patch("litellm_adk.tools.connected_apps.StreamableHTTPMCPClient", side_effect=_make_user_client):
        shared_agent = Agent(
            name="shared_multi_tenant",
            model="gpt-4o",
            connected_apps=manager,
            unconnected_app_policy="hide",
        )

        # 1. Missing user_id fails closed
        with pytest.raises(PermissionError):
            await shared_agent.ainvoke("Check my holdings")

        # Verify create_session accepts metadata and passes tenant_id cleanly
        sess = shared_agent.create_session(user_id="user_a", metadata={"tenant_id": "default"})
        assert sess.metadata["tenant_id"] == "default"

        # 2. Intercept loop.run to inspect run-scoped tools & tool_executor for user_a vs user_b
        observed: Dict[str, Any] = {}

        async def _fake_loop_run(**kwargs):
            exec_obj = kwargs["tool_executor"]
            tool_names = [t["function"]["name"] for t in (kwargs["tools"] or [])]
            result_text = "no_tools"
            if "get_portfolio" in tool_names:
                tool_obj = exec_obj.registry.get_tool("get_portfolio")
                result_text = await tool_obj.func()
            observed[result_text] = tool_names
            return MagicMock(text=result_text, cost_usd=0.0, total_tokens=5, run_id="r1", tool_calls=[])

        shared_agent.loop.run = AsyncMock(side_effect=_fake_loop_run)

        # user_b is NOT connected -> zero INDmoney tools exposed
        res_b = await shared_agent.ainvoke("Check my holdings", user_id="user_b")
        assert res_b.text == "no_tools"
        assert observed["no_tools"] == []

        # Concurrent runs for user_a and user_c on the SAME shared Agent stay strictly isolated
        res_a, res_c = await asyncio.gather(
            shared_agent.ainvoke("Check my holdings", user_id="user_a"),
            shared_agent.ainvoke("Check my holdings", user_id="user_c"),
        )
        assert res_a.text == "portfolio_data_for:user_a"
        assert res_c.text == "portfolio_data_for:user_c"

        # Shared agent.tool_registry was never polluted
        assert shared_agent.tool_registry.list_tools() == []

        # prompt_tool policy exposes connect_indmoney stub for unconnected user_b
        shared_agent.unconnected_app_policy = "prompt_tool"
        tools_b, _ = await shared_agent._prepare_run_tools(None, "user_b", None)
        assert [t["function"]["name"] for t in (tools_b or [])] == ["connect_indmoney"]

    await manager.close()


def test_connections_fastapi_router():
    """Tests FastAPI Connected Apps endpoints for auth gating, OAuth connect/callback, and disconnect."""
    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(200, json={"access_token": "tok_api_1", "token_type": "Bearer"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_oauth_handler)
    backend = MemoryConnectionBackend(encryptor=TokenEncryptor(key=TokenEncryptor.generate_key()))
    manager = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="indmoney",
                name="INDmoney",
                url="https://mcp.indmoney.com/mcp",
                redirect_uri="http://testserver/api/v1/connections/indmoney/callback",
                authorization_endpoint="https://auth.indmoney.com/authorize",
                token_endpoint="https://auth.indmoney.com/token",
                client_id="cid_web",
            )
        ],
        backend=backend,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    api = FastAPI()
    api.include_router(create_connections_router(manager), prefix="/api/v1")
    client = TestClient(api)

    # Unauthenticated request rejected
    assert client.get("/api/v1/connections").status_code == 401

    headers_u1 = {"X-User-Id": "u1", "X-Tenant-Id": "t1"}
    headers_u2 = {"X-User-Id": "u2", "X-Tenant-Id": "t1"}

    listed = client.get("/api/v1/connections", headers=headers_u1)
    assert listed.status_code == 200
    assert listed.json()[0]["status"] == "disconnected"

    started = client.post("/api/v1/connections/indmoney/connect", headers=headers_u1)
    assert started.status_code == 200
    state = started.json()["state"]

    # Wrong user callback rejected with 403
    wrong = client.get(f"/api/v1/connections/indmoney/callback?code=c1&state={state}", headers=headers_u2)
    assert wrong.status_code == 403

    # Start again and complete as u1
    state2 = client.post("/api/v1/connections/indmoney/connect", headers=headers_u1).json()["state"]
    done = client.get(f"/api/v1/connections/indmoney/callback?code=c2&state={state2}", headers=headers_u1)
    assert done.status_code == 200
    assert done.json()["status"] == "connected"

    # u2 still disconnected
    assert client.get("/api/v1/connections", headers=headers_u2).json()[0]["status"] == "disconnected"

    # Disconnect u1
    disc = client.delete("/api/v1/connections/indmoney", headers=headers_u1)
    assert disc.status_code == 200
    assert client.get("/api/v1/connections", headers=headers_u1).json()[0]["status"] == "disconnected"


@pytest.mark.asyncio
async def test_streamable_http_cross_task_close_and_401_cleanup():
    """Verifies StreamableHTTPMCPClient can connect in one task and close in another without anyio cancel-scope errors."""
    from mcp.shared.auth import OAuthToken
    from litellm_adk import StreamableHTTPMCPClient

    def _mcp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(200)
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        method = body.get("method")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "sess-cross-task-1"},
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock-mcp", "version": "1.0"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": []}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_mcp_handler)
    with patch(
        "mcp.shared._httpx_utils.create_mcp_http_client",
        side_effect=lambda **kw: httpx.AsyncClient(transport=transport, **kw),
    ):
        client = StreamableHTTPMCPClient(url="https://mcp.indmoney.com/mcp")
        # Connect in Task 1
        await asyncio.create_task(client.connect())
        assert client.is_connected is True
        assert await client.list_tools() == []
        # Close in Task 2 (different task!) - must NOT raise anyio CancelScope RuntimeError
        await asyncio.create_task(client.close())
        assert client.is_connected is False

    # Also verify 401 failure during real streamable_http_client unwraps cleanly without CancelScope leak
    backend = MemoryConnectionBackend()
    storage = backend.for_user("default", "u_exp", "indmoney")
    await storage.set_tokens(OAuthToken(access_token="expired_tok", token_type="Bearer"))
    app = ConnectedAppSpec(app_id="indmoney", name="INDmoney", url="https://mcp.indmoney.com/mcp")
    auth = UserScopedOAuthAuth(
        app=app,
        storage=storage,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(401))
        ),
    )
    with patch(
        "mcp.shared._httpx_utils.create_mcp_http_client",
        side_effect=lambda **kw: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(401)), **kw
        ),
    ):
        failing_client = StreamableHTTPMCPClient(url="https://mcp.indmoney.com/mcp", auth=auth)
        with pytest.raises(AppNotConnectedError):
            await failing_client.connect()
        assert failing_client.is_connected is False

