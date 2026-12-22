"""Optional FastAPI router factory for multi-tenant Connected Apps OAuth management."""

from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit
import httpx
from pydantic import BaseModel

from .connected_apps import (
    ConnectedAppConfigError,
    ConnectedAppsManager,
    ConnectStartResult,
    OAuthStateError,
    UserConnectionInfo,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI


class StartConnectRequest(BaseModel):
    redirect_uri: Optional[str] = None


class ConnectCredentialsRequest(BaseModel):
    access_token: Optional[str] = None
    credentials: Optional[Dict[str, Any]] = None
    scopes: Optional[str] = None
    expires_in: Optional[float] = None


def _make_default_header_identity() -> Callable[[Any], Awaitable[Tuple[str, str]]]:
    """Builds FastAPI-typed default header identity dependency without requiring FastAPI at module import time."""
    from fastapi import HTTPException, Request

    async def _default_header_identity(request: Request) -> Tuple[str, str]:
        """Default identity extractor reading X-Tenant-Id / X-User-Id; replace with JWT/session auth in production."""
        user_id = request.headers.get("X-User-Id")
        if not user_id or not user_id.strip():
            detail = "Authenticated user identity is required."
            if request.url.path.endswith("/callback"):
                detail = (
                    "Authenticated user identity is required. Browsers do not send X-User-Id headers "
                    "on OAuth redirect callbacks; use a cookie-based get_identity dependency, handle the "
                    "callback via your frontend, or pass allow_public_callback=True for local dev testing."
                )
            raise HTTPException(status_code=401, detail=detail)
        tenant_id = (request.headers.get("X-Tenant-Id") or "default").strip() or "default"
        return tenant_id, user_id.strip()

    return _default_header_identity


async def _handle_oauth_callback(
    manager: ConnectedAppsManager,
    identity_dep: Callable[[Any], Awaitable[Tuple[str, str]]],
    allow_public_callback: bool,
    request: Any,
    code: str,
    state: str,
    expected_app_id: Optional[str] = None,
) -> UserConnectionInfo:
    from fastapi import HTTPException

    identity: Optional[Tuple[str, str]] = None
    try:
        identity = await identity_dep(request)
    except HTTPException as exc:
        if not (allow_public_callback and exc.status_code == 401):
            raise

    try:
        if identity is not None:
            tenant_id, user_id = identity
            return await manager.complete_connect(
                user_id=user_id,
                code=code,
                state=state,
                tenant_id=tenant_id,
                expected_app_id=expected_app_id,
            )
        return await manager.complete_connect_by_state(
            code=code,
            state=state,
            expected_app_id=expected_app_id,
        )
    except OAuthStateError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream OAuth token exchange failed (HTTP {exc.response.status_code}).",
        ) from exc


def create_connections_router(
    manager: ConnectedAppsManager,
    get_identity: Optional[Callable[[Any], Awaitable[Tuple[str, str]]]] = None,
    prefix: str = "/connections",
    allow_public_callback: bool = False,
) -> "APIRouter":
    """Creates a FastAPI APIRouter exposing per-user Connected Apps OAuth endpoints.

    Note: Browsers do not attach custom headers such as `X-User-Id` on OAuth redirect
    callbacks. In production, provide a cookie/session-backed `get_identity` dependency
    (or handle the callback in your frontend and forward `code`/`state` with an Auth header).
    For local CLI/`curl` + browser testing without cookies, set `allow_public_callback=True`
    so the callback binds tokens using the single-use CSPRNG `state` when no identity header is sent.
    """
    try:
        from fastapi import APIRouter, Depends, HTTPException, Query, Request
    except ImportError as exc:
        raise ImportError(
            "FastAPI is required for create_connections_router. "
            "Install it with: pip install \"litellm-adk[fastapi]\""
        ) from exc

    router = APIRouter(prefix=prefix, tags=["Connected Apps"])
    identity_dep = get_identity or _make_default_header_identity()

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
        except (ValueError, ConnectedAppConfigError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/{app_id}/credentials", response_model=UserConnectionInfo)
    async def connect_app_with_credentials(
        app_id: str,
        body: ConnectCredentialsRequest,
        identity: Tuple[str, str] = Depends(identity_dep),
    ) -> UserConnectionInfo:
        tenant_id, user_id = identity
        try:
            return await manager.connect_with_credentials(
                user_id=user_id,
                app_id=app_id,
                access_token=body.access_token,
                credentials=body.credentials,
                scopes=body.scopes,
                expires_in=body.expires_in,
                tenant_id=tenant_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ConnectedAppConfigError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/{app_id}/callback", response_model=UserConnectionInfo)
    async def complete_app_connection(
        app_id: str,
        request: Request,
        code: str = Query(...),
        state: str = Query(...),
    ) -> UserConnectionInfo:
        return await _handle_oauth_callback(
            manager=manager,
            identity_dep=identity_dep,
            allow_public_callback=allow_public_callback,
            request=request,
            code=code,
            state=state,
            expected_app_id=app_id,
        )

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


def mount_connected_apps(
    app: "FastAPI",
    manager: ConnectedAppsManager,
    get_identity: Optional[Callable[[Any], Awaitable[Tuple[str, str]]]] = None,
    prefix: str = "/api/v1",
    connections_prefix: str = "/connections",
    allow_public_callback: bool = False,
    register_custom_callbacks: bool = True,
) -> "APIRouter":
    """Mounts Connected Apps endpoints onto a FastAPI app and auto-registers custom OAuth callback paths.

    Each app keeps its default `{prefix}{connections_prefix}/{app_id}/callback` endpoint. If any
    `ConnectedAppSpec.redirect_uri` specifies a different path (for example `/oauth/callback`
    for providers with fixed callback allowlists), that GET route is registered automatically on `app`.
    """
    from fastapi import Query, Request

    router = create_connections_router(
        manager=manager,
        get_identity=get_identity,
        prefix=connections_prefix,
        allow_public_callback=allow_public_callback,
    )
    app.include_router(router, prefix=prefix)

    if register_custom_callbacks:
        identity_dep = get_identity or _make_default_header_identity()
        base_path = f"{prefix.rstrip('/')}{connections_prefix.rstrip('/')}"
        existing_get_paths = {
            getattr(route, "path", None)
            for route in getattr(app, "routes", [])
            if "GET" in (getattr(route, "methods", None) or set())
        }
        custom_paths: Dict[str, List[str]] = {}
        for spec in manager.list_catalog():
            if not spec.redirect_uri:
                continue
            cb_path = urlsplit(spec.redirect_uri).path or "/"
            default_path = f"{base_path}/{spec.app_id}/callback"
            if cb_path != default_path and cb_path not in existing_get_paths:
                custom_paths.setdefault(cb_path, []).append(spec.app_id)

        for cb_path, app_ids in custom_paths.items():
            target_app = app_ids[0] if len(app_ids) == 1 else None

            def _make_endpoint(expected_app: Optional[str]):
                async def _custom_oauth_callback(
                    request: Request,
                    code: str = Query(...),
                    state: str = Query(...),
                ) -> UserConnectionInfo:
                    return await _handle_oauth_callback(
                        manager=manager,
                        identity_dep=identity_dep,
                        allow_public_callback=allow_public_callback,
                        request=request,
                        code=code,
                        state=state,
                        expected_app_id=expected_app,
                    )

                return _custom_oauth_callback

            app.add_api_route(
                cb_path,
                _make_endpoint(target_app),
                methods=["GET"],
                response_model=UserConnectionInfo,
                tags=["Connected Apps"],
            )

    return router
