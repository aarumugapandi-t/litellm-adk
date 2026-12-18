"""Optional FastAPI router factory for multi-tenant Connected Apps OAuth management."""

from typing import TYPE_CHECKING, Any, Awaitable, Callable, List, Optional, Tuple
from pydantic import BaseModel

from .connected_apps import (
    ConnectedAppsManager,
    ConnectStartResult,
    OAuthStateError,
    UserConnectionInfo,
)

if TYPE_CHECKING:
    from fastapi import APIRouter


class StartConnectRequest(BaseModel):
    redirect_uri: Optional[str] = None


def create_connections_router(
    manager: ConnectedAppsManager,
    get_identity: Optional[Callable[[Any], Awaitable[Tuple[str, str]]]] = None,
    prefix: str = "/connections",
) -> "APIRouter":
    """Creates a FastAPI APIRouter exposing per-user Connected Apps OAuth endpoints."""
    try:
        from fastapi import APIRouter, Depends, HTTPException, Query, Request
    except ImportError as exc:
        raise ImportError(
            "FastAPI is required for create_connections_router. "
            "Install it with: pip install \"litellm-adk[fastapi]\""
        ) from exc

    async def _default_header_identity(request: Request) -> Tuple[str, str]:
        """Default identity extractor reading X-Tenant-Id / X-User-Id; replace with JWT/session auth in production."""
        user_id = request.headers.get("X-User-Id")
        if not user_id or not user_id.strip():
            raise HTTPException(status_code=401, detail="Authenticated user identity is required.")
        tenant_id = (request.headers.get("X-Tenant-Id") or "default").strip() or "default"
        return tenant_id, user_id.strip()

    router = APIRouter(prefix=prefix, tags=["Connected Apps"])
    identity_dep = get_identity or _default_header_identity

    @router.get("", response_model=List[UserConnectionInfo])
    async def list_user_connections(
        identity: Tuple[str, str] = Depends(identity_dep),
    ) -> List[UserConnectionInfo]:
        tenant_id, user_id = identity
        return await manager.list_connections(user_id=user_id, tenant_id=tenant_id)

    @router.post("/{app_id}/connect", response_model=ConnectStartResult)
    async def start_app_connection(
        app_id: str,
        body: Optional[StartConnectRequest] = None,
        identity: Tuple[str, str] = Depends(identity_dep),
    ) -> ConnectStartResult:
        tenant_id, user_id = identity
        try:
            return await manager.start_connect(
                user_id=user_id,
                app_id=app_id,
                tenant_id=tenant_id,
                redirect_uri=body.redirect_uri if body else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/{app_id}/callback", response_model=UserConnectionInfo)
    async def complete_app_connection(
        app_id: str,
        code: str = Query(...),
        state: str = Query(...),
        identity: Tuple[str, str] = Depends(identity_dep),
    ) -> UserConnectionInfo:
        tenant_id, user_id = identity
        try:
            info = await manager.complete_connect(
                user_id=user_id,
                code=code,
                state=state,
                tenant_id=tenant_id,
            )
            if info.app_id != app_id:
                raise HTTPException(status_code=400, detail="OAuth callback app_id mismatch.")
            return info
        except OAuthStateError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/{app_id}")
    async def disconnect_app(
        app_id: str,
        identity: Tuple[str, str] = Depends(identity_dep),
    ) -> dict:
        tenant_id, user_id = identity
        try:
            await manager.disconnect(user_id=user_id, app_id=app_id, tenant_id=tenant_id)
            return {"status": "disconnected", "app_id": app_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
