"""Multi-Tenant Connected Apps Example (FastAPI + INDmoney MCP).

Demonstrates how a multi-tenant web backend isolates external MCP connections per user:
- Users explicitly connect INDmoney via OAuth 2.1 PKCE (`POST /api/v1/connections/indmoney/connect`)
- Tokens are encrypted at rest with `TokenEncryptor` and stored per `(tenant_id, user_id, app_id)`
  in `SQLAlchemyConnectionBackend` (or `RedisConnectionBackend` in distributed deployments)
- A single shared `Agent` executes requests per `user_id`, exposing INDmoney tools ONLY when
  that specific user has an active connection.

Run:
    set ADK_TOKEN_ENCRYPTION_KEY=<generated Fernet key>
    uvicorn examples.connected_apps_server:app --reload
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from litellm_adk import (
    Agent,
    ConnectedAppSpec,
    ConnectedAppsManager,
    SQLAlchemyConnectionBackend,
    TokenEncryptor,
    create_connections_router,
)


def _load_or_create_dev_key(key_file: Path = Path(".connected_apps_dev.key")) -> str:
    """Loads ADK_TOKEN_ENCRYPTION_KEY or persists a local dev key so uvicorn --reload keeps tokens readable."""
    env_key = os.getenv("ADK_TOKEN_ENCRYPTION_KEY")
    if env_key:
        return env_key
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    new_key = TokenEncryptor.generate_key()
    key_file.write_text(new_key, encoding="utf-8")
    try:
        os.chmod(key_file, 0o600)
    except OSError:
        pass
    return new_key


ENCRYPTION_KEY = _load_or_create_dev_key()
DATABASE_URL = os.getenv("ADK_CONNECTIONS_DB_URL", "sqlite+aiosqlite:///./connected_apps.db")

encryptor = TokenEncryptor(key=ENCRYPTION_KEY)
backend = SQLAlchemyConnectionBackend(database_url=DATABASE_URL, encryptor=encryptor)

apps_manager = ConnectedAppsManager(
    apps=[
        ConnectedAppSpec(
            app_id="indmoney",
            name="INDmoney",
            description="Read-only portfolio holdings, mutual funds, and net worth.",
            url="https://mcp.indmoney.com/mcp",
            transport="http",
            auth_type="oauth2",
            redirect_uri=os.getenv(
                "INDMONEY_REDIRECT_URI",
                "http://localhost:8000/api/v1/connections/indmoney/callback",
            ),
        )
    ],
    backend=backend,
)

shared_agent = Agent(
    name="multi_tenant_portfolio_assistant",
    model=os.getenv("LITELLM_MODEL", "command-a-03-2025"),
    base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1"),
    api_key=os.getenv("LITELLM_API_KEY", "sk-1234"),
       
    system_prompt=(
        "You are a helpful financial assistant. Only use external portfolio tools when "
        "available for the authenticated user."
    ),
    connected_apps=apps_manager,
    unconnected_app_policy="prompt_tool",
)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    del fastapi_app
    yield
    await apps_manager.close()
    await shared_agent.aclose()


app = FastAPI(title="LiteLLM ADK Multi-Tenant Connected Apps Example", lifespan=lifespan)
app.include_router(create_connections_router(apps_manager), prefix="/api/v1")


class ChatRequest(BaseModel):
    prompt: str
    session_id: str | None = None


@app.post("/api/v1/chat")
async def chat(
    req: ChatRequest,
    x_user_id: str = Header(..., alias="X-User-Id"),
    x_tenant_id: str = Header("default", alias="X-Tenant-Id"),
):
    if not x_user_id.strip():
        raise HTTPException(status_code=401, detail="X-User-Id header is required.")
    session = shared_agent.create_session(user_id=x_user_id.strip(), metadata={"tenant_id": x_tenant_id.strip()})
    if req.session_id:
        session.id = req.session_id
    result = await shared_agent.ainvoke(req.prompt, session=session, user_id=x_user_id.strip())
    return {
        "session_id": session.id,
        "text": result.text,
        "tool_calls": [c.tool_name for c in result.tool_calls],
    }
