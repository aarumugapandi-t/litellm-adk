# MCP Transports, OAuth 2.1 & Multi-Tenant Connected Apps

LiteLLM ADK provides full support for external **Model Context Protocol (MCP)** integrations across two deployment models:

1. **Single-User / Service Integrations (`mcp_servers`)** — Declarative connections over `stdio`, `sse`, and **Streamable HTTP (`http`)**, including interactive **OAuth 2.1 PKCE** with local disk token caching (`FileTokenStorage`) for CLI tools and single-user agents.
2. **Multi-Tenant Connected Apps (`connected_apps`)** — Per-user OAuth 2.1 PKCE authorization, **Fernet-encrypted** database/Redis token persistence keyed by `(tenant_id, user_id, app_id)`, distributed refresh locking, per-user pooled MCP sessions, and **run-scoped `ToolRegistry` / `ToolExecutor` isolation** inside `Agent`.

Both models share the same underlying MCP client abstractions ([`src/litellm_adk/tools/mcp.py`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp.py)) and remain 100% backward-compatible with existing `stdio` and `sse` agent configurations.

---

## 1. Overall Architecture & Transport Routing

```mermaid
flowchart TD
    App["Application / FastAPI / CLI"] --> Agent["Agent (ainvoke / astream)"]

    Agent -->|"Static or single-user (mcp_servers)"| InitMCP["initialize_mcp_servers()"]
    InitMCP --> Factory["create_mcp_client()"]
    Factory -->|"transport='stdio'"| Stdio["StdioMCPClient (stdio_client)"]
    Factory -->|"transport='sse'"| SSE["SSEMCPClient (sse_client)"]
    Factory -->|"transport='http' or '/mcp' URL"| HTTP["StreamableHTTPMCPClient (streamable_http_client)"]

    HTTP -->|"auth_type='oauth2'"| LocalOAuth["OAuthClientProvider + LoopbackOAuthServer"]
    LocalOAuth --> FileStore["FileTokenStorage (~/.litellm_adk/mcp_oauth)"]

    Agent -->|"Multi-tenant (connected_apps + user_id)"| PrepTools["_prepare_run_tools()"]
    PrepTools -->|"Builds isolated per-run"| RunExec["Run-Scoped ToolRegistry + ToolExecutor"]
    PrepTools -->|"Resolves user's apps"| Manager["ConnectedAppsManager"]
    Manager --> Pool["Per-(tenant_id, user_id, app_id) Client Pool"]
    Pool --> UserHTTP["StreamableHTTPMCPClient + UserScopedOAuthAuth"]
    Manager --> Backend["Encrypted ConnectionBackend (SQLAlchemy / Redis / Memory)"]
    Backend --> Encryptor["TokenEncryptor (Fernet + Key Rotation)"]
```

---

## 2. Single-User Flow: Streamable HTTP + OAuth 2.1 PKCE

Remote MCP servers such as INDmoney (`https://mcp.indmoney.com/mcp`) use **Streamable HTTP** (`/mcp`) and **OAuth 2.1 with PKCE** (RFC 9728 protected resource discovery, RFC 8414 authorization server metadata, and RFC 7591 dynamic client registration).

### Exact Connection & Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Script as "examples/mcp_agent.py"
    participant Agent as "Agent"
    participant Factory as "create_mcp_client()"
    participant OAuth as "OAuthClientProvider"
    participant Loopback as "LoopbackOAuthServer (127.0.0.1)"
    participant Disk as "FileTokenStorage"
    participant MCP as "Remote MCP Server (/mcp)"

    Script->>Agent: "async with agent:"
    Agent->>Factory: "create_mcp_client({transport: 'http', auth_type: 'oauth2', ...})"
    Factory->>Disk: "Check saved redirect port (if any)"
    Factory->>OAuth: "Build OAuthClientProvider + StreamableHTTPMCPClient"
    Agent->>MCP: "StreamableHTTPMCPClient.connect() in dedicated owner task"
    OAuth->>Disk: "get_tokens()"

    alt "No cached token or refresh failed"
        MCP-->>OAuth: "401 Unauthorized"
        OAuth->>MCP: "Discover /.well-known/oauth-protected-resource & register client (RFC 7591)"
        OAuth->>Loopback: "redirect_handler(auth_url) -> start 127.0.0.1:<port>/oauth/callback"
        Loopback-->>Script: "Open browser (or print URL for manual login)"
        Note over Loopback,MCP: "User completes INDmoney login (mobile + OTP + MPIN) and consent"
        MCP-->>Loopback: "GET /oauth/callback?code=...&state=..."
        Loopback-->>OAuth: "Return (code, state) and shut down loopback socket"
        OAuth->>MCP: "POST /token (code + PKCE code_verifier)"
        MCP-->>OAuth: "access_token + refresh_token"
        OAuth->>Disk: "Atomic write (0600) to ~/.litellm_adk/mcp_oauth/<hash>.json"
    end

    OAuth->>MCP: "POST /mcp (Authorization: Bearer <access_token>)"
    MCP-->>Agent: "Session initialized + tools/list"
    Agent->>Agent: "Register MCPTools in tool_registry"
    Script->>Agent: "await agent.ainvoke(user_query)"
```

### Example Configuration ([`examples/mcp_agent.py`](file:///d:/KiBO/litellm-adk/examples/mcp_agent.py))

```python
from litellm_adk import Agent

agent = Agent(
    name="indmoney_portfolio_agent",
    model="command-a-03-2025",
    base_url="http://localhost:4000/v1",
    api_key="sk-1234",
    mcp_servers=[
        {
            "name": "indmoney",
            "transport": "http",
            "url": "https://mcp.indmoney.com/mcp",
            "auth_type": "oauth2",
            "oauth_token_storage": "file",
            "oauth_open_browser": True,
        }
    ],
)

async with agent:
    result = await agent.ainvoke("Summarize my INDmoney portfolio holdings.")
    print(result.text)
```

### `MCPServerConfig` Reference ([`src/litellm_adk/tools/mcp.py`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp.py))

| Field | Default | Description |
|---|---|---|
| `transport` | `"stdio"` | `"stdio"`, `"sse"`, `"http"`, or `"streamable_http"`. URLs ending in `/mcp` auto-detect `"http"`. |
| `url` | `None` | Remote SSE or Streamable HTTP endpoint URL. |
| `terminate_on_close` | `True` | Sends HTTP `DELETE` to terminate the Streamable HTTP session when closing. |
| `auth_type` | `"bearer"` | `"bearer"`, `"api_key"`, `"basic"`, `"oauth2"`, or `"custom"`. |
| `token` / `api_key` | `None` | Static Bearer token or API key (for `bearer` / `api_key` modes). |
| `oauth_token_storage` | `"file"` | `"file"` (persisted under `~/.litellm_adk/mcp_oauth/`) or `"memory"` (ephemeral). |
| `oauth_storage_dir` | `None` | Custom directory for `FileTokenStorage`. |
| `oauth_redirect_port` | `0` | Loopback port (`0` picks a free port and reuses the saved DCR port on future runs). |
| `oauth_scopes` | `None` | Space-delimited OAuth 2.1 scopes. |
| `oauth_timeout` | `300.0` | Maximum seconds to wait for browser OAuth completion. |
| `oauth_open_browser` | `True` | Automatically opens the system browser; prints the URL to stdout as fallback. |

---

## 3. Multi-Tenant Connected Apps Architecture

In a multi-user web or API application, you **must not** share one `OAuthClientProvider` or `FileTokenStorage` across users, and a backend server cannot open `127.0.0.1` loopback browsers for remote clients.

Instead, `litellm-adk` separates:
- **App Catalog (`ConnectedAppSpec`)** — Global metadata describing available external MCP servers (no user secrets).
- **Encrypted User Connections (`ConnectionBackend`)** — Per-user OAuth state, tokens, and `status` (`"connected"`, `"disconnected"`, `"expired"`), strictly keyed by `(tenant_id, user_id, app_id)`.

### Exact Multi-Tenant End-to-End Workflow

```mermaid
sequenceDiagram
    autonumber
    participant Client as "User Browser / Frontend"
    participant API as "FastAPI Server (connected_apps_router + /chat)"
    participant Auth as "Your App Auth (JWT / X-User-Id)"
    participant Mgr as "ConnectedAppsManager"
    participant Store as "Encrypted ConnectionBackend (DB / Redis)"
    participant Agent as "Shared Agent (connected_apps=Mgr)"
    participant MCP as "INDmoney MCP / OAuth Server"

    rect rgb(30, 41, 59)
        Note over Client,MCP: "Phase 1: Unconnected User Gate"
        Client->>API: "POST /api/v1/chat (user_1)"
        API->>Auth: "Verify identity -> (tenant_1, user_1)"
        API->>Agent: "ainvoke(prompt, session, user_id='user_1')"
        Agent->>Mgr: "get_user_tools(user_id='user_1', tenant_id='tenant_1')"
        Mgr->>Store: "get_connection_record('tenant_1', 'user_1', 'indmoney')"
        Store-->>Mgr: "None (disconnected)"
        alt "unconnected_app_policy == 'hide'"
            Mgr-->>Agent: "[] (zero INDmoney tools exposed)"
        else "unconnected_app_policy == 'prompt_tool'"
            Mgr-->>Agent: "[Tool('connect_indmoney')]"
        else "unconnected_app_policy == 'error'"
            Mgr-->>Agent: "raise AppNotConnectedError"
        end
    end

    rect rgb(23, 37, 84)
        Note over Client,MCP: "Phase 2: Explicit User Connect (Web OAuth 2.1 PKCE)"
        Client->>API: "POST /api/v1/connections/indmoney/connect"
        API->>Mgr: "start_connect(user_id='user_1', app_id='indmoney')"
        Mgr->>MCP: "Discover metadata + DCR (if no pre-registered client_id)"
        Mgr->>Store: "save_oauth_state(encrypted PKCE code_verifier + state, TTL)"
        Mgr-->>Client: "{authorize_url, state}"
        Client->>MCP: "User logs in on INDmoney & approves read-only access"
        MCP-->>API: "GET /api/v1/connections/indmoney/callback?code=...&state=..."
        API->>Mgr: "complete_connect(user_id='user_1', code, state)"
        Mgr->>Store: "consume_oauth_state(state) [single-use]"
        Mgr->>Mgr: "Verify pending.user_id == 'user_1' and pending.tenant_id == 'tenant_1'"
        Mgr->>MCP: "POST /token (code + code_verifier)"
        MCP-->>Mgr: "access_token + refresh_token"
        Mgr->>Store: "Encrypt & save tokens under (tenant_1, user_1, indmoney), status='connected'"
        Mgr-->>Client: "UserConnectionInfo(status='connected')"
    end

    rect rgb(20, 83, 45)
        Note over Client,MCP: "Phase 3: Isolated Per-User Execution & Token Refresh"
        Client->>API: "POST /api/v1/chat (user_1)"
        API->>Agent: "ainvoke(prompt, session, user_id='user_1')"
        Agent->>Agent: "current_user_id.set('user_1')"
        Agent->>Mgr: "get_user_tools('user_1', tenant_id='tenant_1')"
        Mgr->>Store: "Verify status == 'connected'"
        Mgr->>MCP: "Get/connect pooled client for ('tenant_1', 'user_1', 'indmoney')"
        Mgr-->>Agent: "User-bound MCPTools"
        Agent->>Agent: "Create run-scoped ToolRegistry + ToolExecutor (shared registry untouched)"
        Agent->>MCP: "Execute tool via UserScopedOAuthAuth (Bearer user_1 token)"
        opt "401 Unauthorized (token expired)"
            MCP-->>Mgr: "401 Unauthorized"
            Mgr->>Store: "Acquire distributed refresh_lock('tenant_1', 'user_1', 'indmoney')"
            Mgr->>MCP: "POST /token (grant_type=refresh_token)"
            alt "Refresh succeeds"
                Mgr->>Store: "Persist rotated encrypted tokens & retry"
            else "Refresh fails (invalid_grant)"
                Mgr->>Store: "set_status('expired') & evict pooled client"
                Mgr-->>Agent: "raise AppNotConnectedError"
            end
        end
    end

    rect rgb(127, 29, 29)
        Note over Client,MCP: "Phase 4: User Disconnect / Revocation"
        Client->>API: "DELETE /api/v1/connections/indmoney (user_1)"
        API->>Mgr: "disconnect('user_1', 'indmoney', tenant_id='tenant_1')"
        Mgr->>MCP: "Best-effort RFC 7009 token revocation"
        Mgr->>Mgr: "Evict & close pooled client for ('tenant_1', 'user_1', 'indmoney')"
        Mgr->>Store: "delete_connection('tenant_1', 'user_1', 'indmoney')"
    end
```

---

## 4. Why Dedicated Owner Tasks Are Used for MCP Transports

The official `mcp` Python SDK (`streamable_http_client`, `sse_client`, `stdio_client`, and `ClientSession`) relies on `anyio.create_task_group()` internally. In `anyio`, a cancel scope **must be exited in the exact same `asyncio.Task` that entered it**—otherwise `anyio` raises:

> `RuntimeError: Attempted to exit cancel scope in a different task than it was entered in`

In a FastAPI/ASGI server, pooled MCP clients are connected during Request Task A, kept alive in `ConnectedAppsManager._pool`, and later closed or evicted during Request Task B or ASGI `lifespan` shutdown.

[`BaseMCPClient._connect_with_owner_task()`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp.py#L188-L246) solves this cleanly:

```mermaid
flowchart LR
    Req1["FastAPI Request Task A"] -->|"connect() spawns"| Owner["Dedicated _owner_task"]
    Owner -->|"Enters AsyncExitStack + anyio TaskGroup"| Session["Live MCP ClientSession"]
    Owner -->|"Sets ready_future & awaits close_event"| Wait["Idle Waiting"]
    Req2["FastAPI Request Task B / Disconnect / Lifespan"] -->|"close() sets close_event & awaits _owner_task"| Wait
    Wait -->|"Same _owner_task exits AsyncExitStack"| Clean["Clean anyio teardown (0 cross-task errors)"]
```

---

## 5. Encrypted Token Backends & Key Management

All multi-tenant storage backends live in [`src/litellm_adk/tools/mcp_store.py`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp_store.py):

| Backend | Recommended For | Encryption & Locking |
|---|---|---|
| **`SQLAlchemyConnectionBackend`** | Single- or multi-instance services using PostgreSQL (`asyncpg`) or SQLite (`aiosqlite`). | Fernet ciphertext stored in `mcp_user_connections` & `mcp_oauth_states`; uses `SELECT ... FOR UPDATE` on non-SQLite dialects. |
| **`RedisConnectionBackend`** | Horizontally scaled Kubernetes / multi-worker deployments (`uvicorn --workers N`). | Fernet ciphertext envelopes with TTL support + distributed `SET NX PX` / Lua-released `refresh_lock()` preventing concurrent refresh-token races. |
| **`MemoryConnectionBackend`** | Unit tests and local in-memory demos. | Optional `TokenEncryptor`, keyed by `(tenant_id, user_id, app_id)`. |

### Encryption & Key Rotation (`TokenEncryptor`)
- Generate a production key once:
  ```bash
  python -c "from litellm_adk import TokenEncryptor; print(TokenEncryptor.generate_key())"
  ```
- Export it as `ADK_TOKEN_ENCRYPTION_KEY` in your deployment environment.
- To rotate keys without invalidating existing user connections, pass `key_id="v2"` and `previous_keys={"v1": old_key}` to `TokenEncryptor(...)`.
- **`FileTokenStorage` vs. `InMemoryTokenStorage` vs. Encrypted DB/Redis:**
  - Use `FileTokenStorage` only for **single-user local CLI scripts** (`~/.litellm_adk/mcp_oauth/`).
  - Use `InMemoryTokenStorage` only for **tests or ephemeral scripts**.
  - Always use `SQLAlchemyConnectionBackend`, `RedisConnectionBackend`, or `EncryptedConnectionBackend` for **multi-tenant production apps**.

### Custom Storage & Pluggable Encryptor (`CustomConnectionStore` & `EncryptorProtocol`)

To store user credentials in an external database or service (MongoDB, DynamoDB, Firestore, Prisma/ORM, REST API) without duplicating Fernet encryption or `key_id` rotation, subclass [`CustomConnectionStore`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp_store.py) (4 async CRUD methods handling opaque `EncryptedConnectionEnvelope` strings) and wrap it in [`EncryptedConnectionBackend`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/mcp_store.py):

```python
from litellm_adk import (
    ConnectedAppsManager,
    CustomConnectionStore,
    EncryptedConnectionBackend,
    EncryptedConnectionEnvelope,
    TokenEncryptor,
)

class MongoConnectionStore(CustomConnectionStore):
    def __init__(self, collection):
        self.col = collection

    async def get_connection_envelope(self, tenant_id: str, user_id: str, app_id: str):
        doc = await self.col.find_one({"tenant_id": tenant_id, "user_id": user_id, "app_id": app_id})
        return EncryptedConnectionEnvelope.model_validate(doc) if doc else None

    async def put_connection_envelope(self, envelope: EncryptedConnectionEnvelope) -> None:
        await self.col.replace_one(
            {"tenant_id": envelope.tenant_id, "user_id": envelope.user_id, "app_id": envelope.app_id},
            envelope.model_dump(mode="json"),
            upsert=True,
        )

    async def list_connection_envelopes(self, tenant_id: str, user_id: str):
        docs = await self.col.find({"tenant_id": tenant_id, "user_id": user_id}).to_list(length=100)
        return [EncryptedConnectionEnvelope.model_validate(d) for d in docs]

    async def delete_connection_envelope(self, tenant_id: str, user_id: str, app_id: str) -> None:
        await self.col.delete_one({"tenant_id": tenant_id, "user_id": user_id, "app_id": app_id})

backend = EncryptedConnectionBackend(
    store=MongoConnectionStore(collection),
    encryptor=TokenEncryptor(),          # Or any custom KMS/Vault EncryptorProtocol
    # state_backend=redis_backend,       # Optional: share OAuth states & locks across workers
)
```

- **Never touches plaintext:** `CustomConnectionStore` only receives ciphertext in `envelope.encrypted_payload` alongside `key_id`.
- **AES-256-GCM AEAD & Cross-Algorithm Rotation (`AESGCMEncryptor`):** Use `AESGCMEncryptor` (256-bit key via `AESGCMEncryptor.generate_key()`, per-write 96-bit CSPRNG nonces, and `key_id` AAD binding) instead of Fernet `TokenEncryptor`, or pass `previous_keys={"v1": TokenEncryptor(old_fernet_key)}` to migrate existing Fernet records seamlessly to AES-GCM.
- **Optional KMS/Vault encryption:** Implement `EncryptorProtocol` (`key_id`, `encrypt_dict()`, `decrypt_dict()`) to replace Fernet/AES-GCM in `EncryptedConnectionBackend`, `SQLAlchemyConnectionBackend`, `RedisConnectionBackend`, or `MemoryConnectionBackend`.
- **Multi-worker OAuth state & locks:** Either override `save_state_envelope` / `consume_state_envelope` / `acquire_refresh_lock` on your store, or pass `state_backend=RedisConnectionBackend(...)`.

### Custom Upstream Authorization (`auth_factory`, API Keys & Bearer Tokens)

`ConnectedAppSpec` supports `auth_type="oauth2" | "bearer" | "api_key" | "custom"` as well as a custom `auth_factory(app, storage) -> httpx.Auth` hook (or a global `auth_factory` default on `ConnectedAppsManager`):

- **Per-User API Keys / Bearer Tokens:** Call `await manager.connect_with_credentials(user_id=..., app_id=..., access_token=...)` (or `POST /api/v1/connections/{app_id}/credentials`). `UserScopedCredentialAuth` injects `Authorization: Bearer <token>` or `<auth_header_name>: <auth_scheme> <token>` (e.g. `X-API-Key`) and marks the connection `"expired"` on `401`.
- **Custom Upstream Auth (`auth_factory`):** Return any sync or async `httpx.Auth` instance reading from `storage.get_tokens()` / `storage.get_credentials()` for custom headers, HMAC signing, OAuth 1.0a, or bespoke token exchange.

---

## 6. Run-Scoped Isolation Inside `Agent`

When `connected_apps` is passed to `Agent` (or `AgentConfig`):
1. `Agent.ainvoke()` and `Agent.astream()` set `current_user_id` (`ContextVar`) from `session.user_id` or `user_id=...`.
2. [`Agent._prepare_run_tools()`](file:///d:/KiBO/litellm-adk/src/litellm_adk/agent/agent.py#L670-L718) fails closed (`PermissionError`) if `user_id` is missing.
3. It clones `self.tool_registry` into a fresh **run-scoped `ToolRegistry`**, mounts only that user's connected app tools (each additionally guarded by `_wrap_user_bound_tool`), and passes a run-scoped `ToolExecutor` to `AgentLoop.run()` / `AgentLoop.stream()`.
4. Shared `agent.tool_registry` is **never modified**, guaranteeing concurrent requests for `user_a` and `user_b` on the same `Agent` instance cannot see or invoke each other's tools.

### `Agent` / `AgentConfig` Parameters

| Parameter | Default | Description |
|---|---|---|
| `connected_apps` | `None` | Instance of `ConnectedAppsManager`. When `None`, standard `mcp_servers` behavior is unchanged. |
| `connected_app_ids` | `None` | Optional subset of `app_id`s from the catalog that this agent is allowed to use. |
| `tenant_id` | `None` | Fallback `tenant_id` if `session.metadata["tenant_id"]` is not set (defaults to `"default"`). |
| `unconnected_app_policy` | `"hide"` | `"hide"` (omit tools), `"prompt_tool"` (expose `connect_<app_id>` stub), or `"error"` (raise `AppNotConnectedError`). |

---

## 7. FastAPI Server Setup & `curl` Walkthrough

[`src/litellm_adk/tools/connected_apps_router.py`](file:///d:/KiBO/litellm-adk/src/litellm_adk/tools/connected_apps_router.py) provides `mount_connected_apps(app, manager, prefix="/api/v1", allow_public_callback=False)` and `create_connections_router(manager, get_identity=..., allow_public_callback=False)` (both exported at top-level `litellm_adk`). `mount_connected_apps(...)` attaches `/api/v1/connections/...` and automatically mounts any non-standard `ConnectedAppSpec.redirect_uri` paths (such as `/oauth/callback` for providers with fixed redirect allowlists). For single-user `Agent(mcp_servers=[...])` scripts requiring `http://localhost:<port>/oauth/callback`, set `oauth_redirect_host="localhost"` on `MCPServerConfig` / `MCPOAuthConfig`. Install the optional extra with `pip install "litellm-adk[fastapi]"` and replace the default header dependency with your JWT or session-cookie verifier in production (`allow_public_callback=True` is intended only for local `curl` + browser redirect testing where the browser does not send `X-User-Id` headers).

See [`examples/connected_apps_server.py`](file:///d:/KiBO/litellm-adk/examples/connected_apps_server.py) for a complete FastAPI app with INDmoney:

```powershell
# PowerShell: Start the example server
$env:LITELLM_MODEL="command-a-03-2025"
$env:LITELLM_BASE_URL="http://localhost:4000/v1"
$env:LITELLM_API_KEY="sk-1234"
uvicorn examples.connected_apps_server:app --reload
```

### API Endpoints & `curl` Testing

```bash
# 1. List connections for user_1
curl.exe -X GET "http://localhost:8000/api/v1/connections" \
  -H "X-User-Id: user_1" \
  -H "X-Tenant-Id: tenant_1"

# 2. Start INDmoney OAuth flow -> returns authorize_url & state
curl.exe -X POST "http://localhost:8000/api/v1/connections/indmoney/connect" \
  -H "X-User-Id: user_1" \
  -H "X-Tenant-Id: tenant_1" \
  -H "Content-Type: application/json" \
  -d "{}"

# 3. Chat as connected user_1
curl.exe -X POST "http://localhost:8000/api/v1/chat" \
  -H "X-User-Id: user_1" \
  -H "X-Tenant-Id: tenant_1" \
  -H "Content-Type: application/json" \
  -d "{\"prompt\": \"Summarize my INDmoney portfolio holdings.\"}"

# 4. Disconnect user_1
curl.exe -X DELETE "http://localhost:8000/api/v1/connections/indmoney" \
  -H "X-User-Id: user_1" \
  -H "X-Tenant-Id: tenant_1"
```

---

## 8. Security Checklist & Troubleshooting

### Production Security Checklist
- Always inject a verified `(tenant_id, user_id)` via `get_identity` from your auth middleware/JWT—never trust raw user-supplied headers in production.
- Always set a persistent `ADK_TOKEN_ENCRYPTION_KEY` from a secrets manager/KMS.
- Use HTTPS for `redirect_uri` in production and match it with your reverse proxy/API gateway URL.
- Use `RedisConnectionBackend` when running multiple Uvicorn/Gunicorn workers or containers so refresh-token rotation locks are distributed.

### Common Errors & Fixes
- **`Failed to decrypt stored MCP OAuth payload ... ADK_TOKEN_ENCRYPTION_KEY does not match`**: Existing DB/Redis rows were encrypted with a different key (for example, an ephemeral dev key from an earlier run). Set the original key (or `previous_keys`), or call `DELETE /api/v1/connections/{app_id}` (or delete the local dev DB) and reconnect.
- **`PermissionError: Multi-tenant MCP access requires a verified non-empty user_id`**: `Agent.ainvoke()` / `astream()` was called with `connected_apps` enabled but no `user_id` or `Session.user_id`. Pass `user_id=...` or a `Session` with `user_id`.
- **`403 Forbidden` (`OAuthStateError`) on `/callback`**: The OAuth `state` expired, was already consumed, or the authenticated user completing the callback differs from the user who started `/connect`.
