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



@pytest.mark.asyncio
async def test_non_dcr_provider_missing_client_id_and_basic_auth_flow():
    """Verifies non-DCR OAuth servers (like X) report actionable config errors and support client_secret_basic."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from litellm_adk.tools.connected_apps import ConnectedAppConfigError

    seen_basic_auth: List[str] = []

    def _x_oauth_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={"authorization_servers": ["https://api.x.com"]})
        if path == "/.well-known/oauth-authorization-server":
            return httpx.Response(
                200,
                json={
                    "authorization_endpoint": "https://x.com/i/oauth2/authorize",
                    "token_endpoint": "https://api.x.com/2/oauth2/token",
                    "token_endpoint_auth_methods_supported": ["client_secret_basic"],
                },
            )
        if path == "/2/oauth2/token":
            auth_hdr = request.headers.get("authorization", "")
            seen_basic_auth.append(auth_hdr)
            assert auth_hdr.startswith("Basic ")
            body = parse_qs(request.content.decode("utf-8"))
            assert "client_secret" not in body
            if body.get("grant_type") == ["authorization_code"]:
                return httpx.Response(
                    200,
                    json={
                        "access_token": "x_access_1",
                        "token_type": "Bearer",
                        "refresh_token": "x_refresh_1",
                        "expires_in": 3600,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "access_token": "x_access_2",
                    "token_type": "Bearer",
                    "refresh_token": "x_refresh_2",
                    "expires_in": 3600,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_x_oauth_handler)
    encryptor = TokenEncryptor(key=TokenEncryptor.generate_key())

    # 1. Missing client_id on non-DCR provider -> ConnectedAppConfigError + HTTP 400 in router
    unconfigured_mgr = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="x",
                name="X",
                url="https://api.x.com/mcp",
                redirect_uri="http://localhost:8000/api/v1/connections/x/callback",
            )
        ],
        backend=MemoryConnectionBackend(encryptor=encryptor),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    with pytest.raises(ConnectedAppConfigError, match="does not advertise an OAuth registration_endpoint"):
        await unconfigured_mgr.start_connect(user_id="u1", app_id="x")

    api = FastAPI()
    api.include_router(create_connections_router(unconfigured_mgr), prefix="/api/v1")
    resp = TestClient(api).post("/api/v1/connections/x/connect", headers={"X-User-Id": "u1"})
    assert resp.status_code == 400
    assert "client_id" in resp.json()["detail"]

    # 2. Pre-registered client_id + client_secret with client_secret_basic works end-to-end
    configured_mgr = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="x",
                name="X",
                url="https://api.x.com/mcp",
                client_id="x_client_id",
                client_secret="x_client_secret",
                scopes="tweet.read users.read offline.access",
                redirect_uri="http://localhost:8000/api/v1/connections/x/callback",
            )
        ],
        backend=MemoryConnectionBackend(encryptor=encryptor),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    started = await configured_mgr.start_connect(user_id="u1", app_id="x")
    assert "client_id=x_client_id" in started.authorize_url
    info = await configured_mgr.complete_connect(user_id="u1", code="auth_code", state=started.state)
    assert info.status == "connected"

    storage = configured_mgr.backend.for_user("default", "u1", "x")
    auth = UserScopedOAuthAuth(
        app=configured_mgr.get_app("x"),
        storage=storage,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    refreshed = await auth._refresh_tokens(failed_access_token="x_access_1")
    assert refreshed is not None and refreshed.access_token == "x_access_2"
    assert len(seen_basic_auth) == 2


def test_router_callback_identity_modes():
    """Verifies strict default callback auth vs explicit allow_public_callback=True browser redirect mode."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={"access_token": "tok_browser", "token_type": "Bearer", "expires_in": 3600},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_oauth_handler)
    encryptor = TokenEncryptor(key=TokenEncryptor.generate_key())
    backend = MemoryConnectionBackend(encryptor=encryptor)
    mgr = ConnectedAppsManager(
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

    # 1. Default strict router rejects browser callback without headers -> 401 with actionable message
    strict_api = FastAPI()
    strict_api.include_router(create_connections_router(mgr), prefix="/api/v1")
    strict_client = TestClient(strict_api)
    state_strict = strict_client.post(
        "/api/v1/connections/indmoney/connect",
        headers={"X-User-Id": "u1"},
    ).json()["state"]
    no_hdr = strict_client.get(f"/api/v1/connections/indmoney/callback?code=c1&state={state_strict}")
    assert no_hdr.status_code == 401
    assert "allow_public_callback=True" in no_hdr.json()["detail"]

    # 2. allow_public_callback=True completes browser redirect without X-User-Id, still enforces user match if header sent
    dev_api = FastAPI()
    dev_api.include_router(create_connections_router(mgr, allow_public_callback=True), prefix="/api/v1")
    dev_client = TestClient(dev_api)

    state_mismatch = dev_client.post(
        "/api/v1/connections/indmoney/connect",
        headers={"X-User-Id": "u1"},
    ).json()["state"]
    mismatch_res = dev_client.get(
        f"/api/v1/connections/indmoney/callback?code=c1&state={state_mismatch}",
        headers={"X-User-Id": "u2"},
    )
    assert mismatch_res.status_code == 403

    state_browser = dev_client.post(
        "/api/v1/connections/indmoney/connect",
        headers={"X-User-Id": "u1"},
    ).json()["state"]
    ok_res = dev_client.get(f"/api/v1/connections/indmoney/callback?code=c1&state={state_browser}")
    assert ok_res.status_code == 200
    assert ok_res.json()["status"] == "connected"


@pytest.mark.asyncio
async def test_custom_connection_store_and_custom_encryptor_protocol():
    """Verifies CustomConnectionStore + EncryptedConnectionBackend + custom KMS-style EncryptorProtocol."""
    from contextlib import asynccontextmanager
    from litellm_adk import (
        CustomConnectionStore,
        EncryptedConnectionBackend,
        EncryptedConnectionEnvelope,
        EncryptedOAuthStateEnvelope,
        EncryptorProtocol,
        TokenEncryptor,
    )

    class _MockKMSEncryptor:
        """Simulates a custom KMS/Vault encryptor with multi-version key_id rotation."""

        def __init__(self, key_id: str) -> None:
            self.key_id = key_id
            self._prefix = {"kms-v1": "V1:", "kms-v2": "V2:"}

        def encrypt_dict(self, payload: Dict[str, Any]) -> str:
            import base64
            import json
            raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
            return f"{self._prefix[self.key_id]}{raw}"

        def decrypt_dict(self, ciphertext: str, key_id: Optional[str] = None) -> Dict[str, Any]:
            import base64
            import json
            expected = self._prefix[key_id or self.key_id]
            assert ciphertext.startswith(expected)
            raw = base64.urlsafe_b64decode(ciphertext[len(expected):].encode("ascii")).decode("utf-8")
            return json.loads(raw)

    class _DictCustomStore(CustomConnectionStore):
        def __init__(self) -> None:
            self.rows: Dict[tuple[str, str, str], EncryptedConnectionEnvelope] = {}
            self.states: Dict[str, EncryptedOAuthStateEnvelope] = {}
            self.locks_acquired = 0
            self.closed = False

        async def get_connection_envelope(self, tenant_id: str, user_id: str, app_id: str):
            return self.rows.get((tenant_id, user_id, app_id))

        async def put_connection_envelope(self, envelope: EncryptedConnectionEnvelope) -> None:
            self.rows[(envelope.tenant_id, envelope.user_id, envelope.app_id)] = envelope

        async def list_connection_envelopes(self, tenant_id: str, user_id: str):
            return [v for (t, u, _), v in self.rows.items() if t == tenant_id and u == user_id]

        async def delete_connection_envelope(self, tenant_id: str, user_id: str, app_id: str) -> None:
            self.rows.pop((tenant_id, user_id, app_id), None)

        async def save_state_envelope(self, envelope: EncryptedOAuthStateEnvelope) -> None:
            self.states[envelope.state] = envelope

        async def consume_state_envelope(self, state: str):
            return self.states.pop(state, None)

        @asynccontextmanager
        async def acquire_refresh_lock(self, tenant_id: str, user_id: str, app_id: str, timeout_seconds: float = 15.0):
            self.locks_acquired += 1
            yield

        async def close(self) -> None:
            self.closed = True

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/oauth2/token":
            body = parse_qs(request.content.decode("utf-8"))
            if body.get("grant_type") == ["authorization_code"]:
                return httpx.Response(
                    200,
                    json={
                        "access_token": "custom_tok_1",
                        "token_type": "Bearer",
                        "refresh_token": "custom_ref_1",
                        "expires_in": 3600,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "access_token": "custom_tok_2",
                    "token_type": "Bearer",
                    "refresh_token": "custom_ref_2",
                    "expires_in": 3600,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_oauth_handler)
    kms_v1 = _MockKMSEncryptor("kms-v1")
    assert isinstance(kms_v1, EncryptorProtocol)
    assert isinstance(TokenEncryptor(key=TokenEncryptor.generate_key()), EncryptorProtocol)

    store = _DictCustomStore()
    backend_v1 = EncryptedConnectionBackend(store=store, encryptor=kms_v1)

    mgr_v1 = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="x",
                name="X",
                url="https://api.x.com/mcp",
                authorization_endpoint="https://x.com/i/oauth2/authorize",
                token_endpoint="https://api.x.com/2/oauth2/token",
                client_id="cid_custom",
                redirect_uri="http://localhost:8000/callback",
            )
        ],
        backend=backend_v1,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    started = await mgr_v1.start_connect(user_id="u_custom", app_id="x", tenant_id="t_custom")
    # OAuth state stored encrypted in custom store
    assert len(store.states) == 1
    assert store.states[started.state].encrypted_payload.startswith("V1:")

    info = await mgr_v1.complete_connect(user_id="u_custom", code="code1", state=started.state, tenant_id="t_custom")
    assert info.status == "connected"
    assert len(store.states) == 0

    stored_env = store.rows[("t_custom", "u_custom", "x")]
    assert stored_env.key_id == "kms-v1"
    assert stored_env.encrypted_payload.startswith("V1:")
    assert "custom_tok_1" not in stored_env.encrypted_payload
    # Listing works without touching plaintext tokens
    records = await backend_v1.list_user_records("t_custom", "u_custom")
    assert len(records) == 1 and records[0].status == "connected"

    # Simulate key rotation to kms-v2 reading kms-v1 envelope and re-encrypting under kms-v2
    kms_v2 = _MockKMSEncryptor("kms-v2")
    backend_v2 = EncryptedConnectionBackend(store=store, encryptor=kms_v2)
    storage_v2 = backend_v2.for_user("t_custom", "u_custom", "x")
    auth = UserScopedOAuthAuth(
        app=mgr_v1.get_app("x"),
        storage=storage_v2,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    refreshed = await auth._refresh_tokens(failed_access_token="custom_tok_1")
    assert refreshed is not None and refreshed.access_token == "custom_tok_2"
    assert store.locks_acquired == 1
    assert store.rows[("t_custom", "u_custom", "x")].key_id == "kms-v2"

    # Hybrid mode: 4-method minimal store (no state/lock overrides) + MemoryConnectionBackend as state_backend
    class _Minimal4MethodStore(CustomConnectionStore):
        def __init__(self) -> None:
            self.rows: Dict[tuple[str, str, str], EncryptedConnectionEnvelope] = {}

        async def get_connection_envelope(self, tenant_id: str, user_id: str, app_id: str):
            return self.rows.get((tenant_id, user_id, app_id))

        async def put_connection_envelope(self, envelope: EncryptedConnectionEnvelope) -> None:
            self.rows[(envelope.tenant_id, envelope.user_id, envelope.app_id)] = envelope

        async def list_connection_envelopes(self, tenant_id: str, user_id: str):
            return [v for (t, u, _), v in self.rows.items() if t == tenant_id and u == user_id]

        async def delete_connection_envelope(self, tenant_id: str, user_id: str, app_id: str) -> None:
            self.rows.pop((tenant_id, user_id, app_id), None)

    fernet = TokenEncryptor(key=TokenEncryptor.generate_key())
    state_delegate = MemoryConnectionBackend(encryptor=fernet)
    hybrid_backend = EncryptedConnectionBackend(
        store=_Minimal4MethodStore(),
        encryptor=fernet,
        state_backend=state_delegate,
    )
    mgr_hybrid = ConnectedAppsManager(
        apps=[mgr_v1.get_app("x")],
        backend=hybrid_backend,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    st = await mgr_hybrid.start_connect(user_id="u_hyb", app_id="x")
    done = await mgr_hybrid.complete_connect(user_id="u_hyb", code="code_hyb", state=st.state)
    assert done.status == "connected"
    assert "custom_tok_1" not in next(iter(hybrid_backend._store.rows.values())).encrypted_payload
    await mgr_hybrid.disconnect(user_id="u_hyb", app_id="x")
    assert await hybrid_backend.get_connection_record("default", "u_hyb", "x") is None

    await mgr_v1.close()
    assert store.closed is True


@pytest.mark.asyncio
async def test_aes_gcm_encryptor_and_fernet_migration():
    """Verifies AESGCMEncryptor AEAD, nonce uniqueness, AAD binding, and Fernet -> AES-GCM rotation."""
    from litellm_adk import AESGCMEncryptor, EncryptorProtocol, TokenEncryptor

    fernet_key = TokenEncryptor.generate_key()
    fernet = TokenEncryptor(key=fernet_key, key_id="v1")

    gcm_key = AESGCMEncryptor.generate_key()
    gcm_v1 = AESGCMEncryptor(key=gcm_key, key_id="gcm-v1")
    assert isinstance(gcm_v1, EncryptorProtocol)

    payload = {"tokens": {"access_token": "secret_123"}, "status": "connected"}
    ct1 = gcm_v1.encrypt_dict(payload)
    ct2 = gcm_v1.encrypt_dict(payload)
    assert ct1.startswith("gcm1:") and ct1 != ct2  # fresh 96-bit nonce every write
    assert gcm_v1.decrypt_dict(ct1, key_id="gcm-v1") == payload

    # Wrong key_id AAD fails authentication tag verification
    with pytest.raises(ValueError, match="Failed to decrypt"):
        gcm_v1.decrypt_dict(ct1, key_id="gcm-v2")

    # Cross-algorithm rotation: decrypt old Fernet 'v1' rows while writing new AES-GCM 'gcm-v2'
    old_fernet_ct = fernet.encrypt_dict(payload)
    gcm_v2 = AESGCMEncryptor(
        key=AESGCMEncryptor.generate_key(),
        key_id="gcm-v2",
        previous_keys={"v1": fernet, "gcm-v1": gcm_key},
    )
    assert gcm_v2.decrypt_dict(old_fernet_ct, key_id="v1") == payload
    assert gcm_v2.decrypt_dict(ct1, key_id="gcm-v1") == payload


@pytest.mark.asyncio
async def test_custom_auth_factory_and_credential_connections():
    """Verifies auth_factory (sync/async), api_key/bearer UserScopedCredentialAuth, and router /credentials."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from litellm_adk import AESGCMEncryptor, ConnectedAppConfigError, MCPTool, StreamableHTTPMCPClient

    seen_headers: List[Dict[str, Optional[str]]] = []

    class _CustomSigningAuth(httpx.Auth):
        def __init__(self, app: ConnectedAppSpec, storage: ScopedUserTokenStorage) -> None:
            self.app = app
            self.storage = storage

        async def async_auth_flow(self, request: httpx.Request):
            creds = await self.storage.get_credentials()
            if not creds.get("signing_secret"):
                raise AppNotConnectedError(self.app.app_id, self.storage.user_id, self.storage.tenant_id)
            request.headers["X-Custom-Sig"] = f"sig:{creds['signing_secret']}:{self.storage.user_id}"
            yield request

    async def _async_custom_factory(app: ConnectedAppSpec, storage: ScopedUserTokenStorage) -> httpx.Auth:
        return _CustomSigningAuth(app, storage)

    def _mcp_transport(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            {
                "path": request.url.path,
                "api_key": request.headers.get("x-service-key"),
                "custom_sig": request.headers.get("x-custom-sig"),
                "auth": request.headers.get("authorization"),
            }
        )
        if request.url.path == "/api_key_app/mcp" and request.headers.get("x-service-key") == "Token expired_key":
            return httpx.Response(401)
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "mcp-session-id": "s_custom"},
            json={"jsonrpc": "2.0", "id": 1, "result": {}},
        )

    transport = httpx.MockTransport(_mcp_transport)
    backend = MemoryConnectionBackend(encryptor=AESGCMEncryptor(key=AESGCMEncryptor.generate_key()))
    mgr = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="apikey_app",
                name="API Key App",
                url="https://example.com/api_key_app/mcp",
                auth_type="api_key",
                auth_header_name="X-Service-Key",
                auth_scheme="Token",
            ),
            ConnectedAppSpec(
                app_id="custom_app",
                name="Custom Auth App",
                url="https://example.com/custom_app/mcp",
                auth_type="custom",
                auth_factory=_async_custom_factory,
            ),
        ],
        backend=backend,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    # Calling start_connect on non-oauth2 app fails clearly
    with pytest.raises(ConnectedAppConfigError, match="connect_with_credentials"):
        await mgr.start_connect(user_id="u1", app_id="apikey_app")

    # FastAPI /credentials endpoint stores encrypted credentials cleanly
    api = FastAPI()
    api.include_router(create_connections_router(mgr), prefix="/api/v1")
    client = TestClient(api)

    r1 = client.post(
        "/api/v1/connections/apikey_app/credentials",
        headers={"X-User-Id": "u1"},
        json={"access_token": "k_u1"},
    )
    assert r1.status_code == 200 and r1.json()["status"] == "connected"

    r2 = client.post(
        "/api/v1/connections/custom_app/credentials",
        headers={"X-User-Id": "u1"},
        json={"credentials": {"signing_secret": "s_u1"}},
    )
    assert r2.status_code == 200 and r2.json()["status"] == "connected"

    # Connect MCP clients cleanly and verify custom auth headers were emitted per-user
    async def _fake_connect(self_client):
        req = httpx.Request("POST", self_client.url, json={"jsonrpc": "2.0", "method": "initialize", "id": 1})
        async with httpx.AsyncClient(transport=transport, auth=self_client.auth) as hc:
            await hc.send(req)
        self_client._tools_cache = [
            MCPTool(name="ping", description="Ping", parameters={}, call_handler=AsyncMock(return_value="ok"))
        ]
        self_client._connected = True

    with patch.object(StreamableHTTPMCPClient, "connect", new=_fake_connect), patch.object(
        StreamableHTTPMCPClient, "get_tools", new=AsyncMock(return_value=[])
    ), patch.object(StreamableHTTPMCPClient, "close", new=AsyncMock()):
        await mgr.get_user_tools(user_id="u1")
        assert any(h["api_key"] == "Token k_u1" for h in seen_headers)
        assert any(h["custom_sig"] == "sig:s_u1:u1" for h in seen_headers)

        # User u2 remains completely isolated / disconnected
        assert await mgr.get_user_tools(user_id="u2") == []

        # 401 on credential auth marks connection expired and hides tools
        await mgr.connect_with_credentials(user_id="u1", app_id="apikey_app", access_token="expired_key")
        with pytest.raises(AppNotConnectedError):
            await mgr.get_user_tools(user_id="u1", app_ids=["apikey_app"], unconnected_policy="error")
        rec_after_401 = await backend.get_connection_record("default", "u1", "apikey_app")
        assert rec_after_401 is not None and rec_after_401.status == "expired"

    await mgr.close()


@pytest.mark.asyncio
async def test_dcr_redirect_uri_allowlist_mismatch_fails_early():
    """Verifies servers returning fixed DCR redirect_uris fail early with ConnectedAppConfigError."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def _groww_like_oauth(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(200, json={"authorization_servers": ["https://api.groww.in/"]})
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(
                200,
                json={
                    "authorization_endpoint": "https://groww.in/oauth/authorize",
                    "token_endpoint": "https://api.groww.in/oauth2/v1/token",
                    "registration_endpoint": "https://api.groww.in/oauth2/v1/register",
                    "token_endpoint_auth_methods_supported": ["client_secret_basic"],
                },
            )
        if request.url.path == "/oauth2/v1/register":
            return httpx.Response(
                200,
                json={
                    "client_id": "static_groww_cid",
                    "client_secret": "static_groww_secret",
                    "redirect_uris": [
                        "http://localhost:52155/oauth/callback",
                        "https://claude.ai/api/mcp/auth_callback",
                    ],
                    "grant_types": ["authorization_code"],
                    "token_endpoint_auth_method": "client_secret_basic",
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_groww_like_oauth)
    mgr = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="groww",
                name="Groww",
                url="https://mcp.groww.in/mcp/",
                redirect_uri="http://localhost:8000/api/v1/connections/groww/callback",
            )
        ],
        backend=MemoryConnectionBackend(),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    api = FastAPI()
    api.include_router(create_connections_router(mgr), prefix="/api/v1")
    resp = TestClient(api).post("/api/v1/connections/groww/connect", headers={"X-User-Id": "u1"})
    assert resp.status_code == 400
    assert "allowlisted redirect_uris" in resp.json()["detail"]
    assert "http://localhost:52155/oauth/callback" in resp.json()["detail"]
    # Broken registration must not be persisted
    assert await mgr.backend.for_user("default", "u1", "groww").get_client_info() is None

    # Using an allowlisted redirect_uri succeeds and honors client_secret_basic from DCR
    ok = await mgr.start_connect(
        user_id="u1",
        app_id="groww",
        redirect_uri="http://localhost:52155/oauth/callback",
    )
    assert "client_id=static_groww_cid" in ok.authorize_url


@pytest.mark.asyncio
async def test_mount_connected_apps_and_localhost_loopback():
    """Verifies mount_connected_apps preserves per-app callbacks, auto-mounts custom paths, and supports localhost loopback."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from litellm_adk import LoopbackOAuthServer, MCPOAuthConfig, mount_connected_apps

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(200, json={"access_token": "tok_ok", "token_type": "Bearer"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_oauth_handler)
    mgr = ConnectedAppsManager(
        apps=[
            ConnectedAppSpec(
                app_id="indmoney",
                name="INDmoney",
                url="https://mcp.indmoney.com/mcp",
                authorization_endpoint="https://auth.example.com/authorize",
                token_endpoint="https://auth.example.com/token",
                client_id="cid_ind",
                redirect_uri="http://localhost:52155/api/v1/connections/indmoney/callback",
            ),
            ConnectedAppSpec(
                app_id="groww",
                name="Groww",
                url="https://mcp.groww.in/mcp/",
                authorization_endpoint="https://groww.in/oauth/authorize",
                token_endpoint="https://api.groww.in/token",
                client_id="cid_groww",
                redirect_uri="http://localhost:52155/oauth/callback",
            ),
        ],
        backend=MemoryConnectionBackend(),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    api = FastAPI()
    mount_connected_apps(api, mgr, prefix="/api/v1", allow_public_callback=True)
    client = TestClient(api)

    # 1. Groww custom callback path (/oauth/callback) works automatically
    st_groww = client.post("/api/v1/connections/groww/connect", headers={"X-User-Id": "u1"}).json()["state"]
    cb_groww = client.get(f"/oauth/callback?code=cg&state={st_groww}")
    assert cb_groww.status_code == 200 and cb_groww.json()["app_id"] == "groww"

    # 2. INDmoney keeps its individual callback path and cannot be completed on Groww-only /oauth/callback
    st_ind = client.post("/api/v1/connections/indmoney/connect", headers={"X-User-Id": "u1"}).json()["state"]
    assert client.get(f"/oauth/callback?code=ci&state={st_ind}").status_code == 403

    st_ind2 = client.post("/api/v1/connections/indmoney/connect", headers={"X-User-Id": "u1"}).json()["state"]
    cb_ind = client.get(f"/api/v1/connections/indmoney/callback?code=ci&state={st_ind2}")
    assert cb_ind.status_code == 200 and cb_ind.json()["app_id"] == "indmoney"

    # 3. Single-user LoopbackOAuthServer supports localhost host mode
    cfg = MCPOAuthConfig(redirect_host="localhost")
    assert cfg.redirect_host == "localhost"
    srv = LoopbackOAuthServer(host="localhost", callback_path="/oauth/callback")
    assert srv.redirect_uri == f"http://localhost:{srv.port}/oauth/callback"
    await srv.start()
    try:
        async with httpx.AsyncClient(trust_env=False) as hc:
            res = await hc.get(f"{srv.redirect_uri}?code=abc&state=xyz")
            assert res.status_code == 200
        code, state = await srv.wait_for_callback()
        assert (code, state) == ("abc", "xyz")
    finally:
        await srv.stop()
