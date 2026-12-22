"""Multi-tenant Connected Apps manager with Web OAuth 2.1 PKCE and per-user MCP client pooling."""

from __future__ import annotations

import asyncio
import inspect
import logging
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, Field

from ..session.session import current_user_id
from .base import Tool
from .mcp import BaseMCPClient, MCPTool, SSEMCPClient, StreamableHTTPMCPClient
from .mcp_store import (
    ConnectionBackend,
    ConnectionStatus,
    OAuthPendingState,
    ScopedUserTokenStorage,
    _require_identity,
)
from .permissions import ToolPermission

logger = logging.getLogger(__name__)


class AppNotConnectedError(RuntimeError):
    """Raised when a user invokes or requires an external app they have not connected."""

    def __init__(self, app_id: str, user_id: str, tenant_id: str = "default", message: Optional[str] = None) -> None:
        self.app_id = app_id
        self.user_id = user_id
        self.tenant_id = tenant_id
        super().__init__(
            message or f"App '{app_id}' is not connected for user '{user_id}' (tenant '{tenant_id}')."
        )


class OAuthStateError(PermissionError):
    """Raised when an OAuth callback state is invalid, expired, replayed, or belongs to another user."""


class ConnectedAppConfigError(RuntimeError):
    """Raised when a ConnectedAppSpec is missing required OAuth client registration settings."""


def _apply_token_client_auth(
    form_data: Dict[str, str],
    client_id: Optional[str],
    client_secret: Optional[str],
    auth_method: Optional[str],
) -> Optional[httpx.BasicAuth]:
    """Attaches OAuth client credentials using either Basic Auth or form body fields."""
    if auth_method == "client_secret_basic" and client_id and client_secret:
        return httpx.BasicAuth(client_id, client_secret)
    if client_id:
        form_data["client_id"] = client_id
    if client_secret:
        form_data["client_secret"] = client_secret
    return None


class ConnectedAppSpec(BaseModel):
    """Global catalog definition for an external MCP integration (contains no user tokens)."""

    app_id: str = Field(..., min_length=1, description="Unique identifier for the app (e.g. 'indmoney').")
    name: str = Field(..., min_length=1, description="Human-friendly display name.")
    description: str = Field(default="", description="Short description of the app capabilities.")
    url: str = Field(..., description="Remote MCP server endpoint URL.")
    transport: Literal["http", "sse"] = Field(default="http", description="MCP transport protocol.")
    auth_type: Literal["oauth2", "bearer", "api_key", "custom"] = Field(
        default="oauth2",
        description="Authentication type: 'oauth2', 'bearer', 'api_key', or 'custom' (with auth_factory).",
    )
    auth_header_name: Optional[str] = Field(
        default=None,
        description="HTTP header name for 'api_key' auth (defaults to 'X-API-Key').",
    )
    auth_scheme: Optional[str] = Field(
        default=None,
        description="Optional auth scheme prefix (e.g. 'Bearer' or 'Token').",
    )
    auth_factory: Optional[Callable[["ConnectedAppSpec", ScopedUserTokenStorage], Any]] = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Optional factory (sync or async) returning a custom httpx.Auth handler per user.",
    )
    scopes: Optional[str] = Field(default=None, description="Space-delimited OAuth scopes.")
    redirect_uri: Optional[str] = Field(
        default=None,
        description="Public HTTPS OAuth callback URI registered for this app.",
    )
    client_id: Optional[str] = Field(default=None, description="Optional pre-registered OAuth client_id.")
    client_secret: Optional[str] = Field(default=None, repr=False, description="Optional OAuth client_secret.")
    client_metadata_url: Optional[str] = Field(default=None, description="Optional HTTPS CIMD metadata URL.")
    client_name: str = Field(default="LiteLLM ADK Connected App", description="Client name for dynamic registration.")
    authorization_endpoint: Optional[str] = Field(default=None, description="Optional explicit OAuth authorize URL.")
    token_endpoint: Optional[str] = Field(default=None, description="Optional explicit OAuth token URL.")
    registration_endpoint: Optional[str] = Field(default=None, description="Optional explicit DCR endpoint.")
    revocation_endpoint: Optional[str] = Field(default=None, description="Optional RFC 7009 revocation URL.")
    timeout: float = Field(default=30.0, gt=0)
    sse_read_timeout: float = Field(default=300.0, gt=0)

    def __repr__(self) -> str:
        return (
            f"ConnectedAppSpec(app_id={self.app_id!r}, name={self.name!r}, "
            f"url={self.url!r}, transport={self.transport!r})"
        )


class UserConnectionInfo(BaseModel):
    """Per-user connection status view returned to API callers and UIs."""

    app_id: str
    name: str
    description: str = ""
    status: ConnectionStatus = "disconnected"
    scopes: Optional[str] = None
    connected_at: Optional[float] = None
    expires_at: Optional[float] = None


class ConnectStartResult(BaseModel):
    """Result returned when initiating a web OAuth connection for a user."""

    app_id: str
    authorize_url: str
    state: str
    expires_at: float


class UserScopedOAuthAuth(httpx.Auth):
    """httpx.Auth handler backed by a single user's encrypted TokenStorage with distributed refresh locking."""

    requires_request_body = False
    requires_response_body = True

    def __init__(
        self,
        app: ConnectedAppSpec,
        storage: ScopedUserTokenStorage,
        http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        self.app = app
        self.storage = storage
        self._http_client_factory = http_client_factory or (lambda: httpx.AsyncClient(timeout=app.timeout))

    async def async_auth_flow(self, request: httpx.Request):
        tokens = await self.storage.get_tokens()
        if tokens is None or not getattr(tokens, "access_token", None):
            raise AppNotConnectedError(self.app.app_id, self.storage.user_id, self.storage.tenant_id)

        request.headers["Authorization"] = f"Bearer {tokens.access_token}"
        response = yield request

        if response.status_code == 401:
            await response.aread()
            refreshed = await self._refresh_tokens(failed_access_token=tokens.access_token)
            if refreshed is None or not getattr(refreshed, "access_token", None):
                raise AppNotConnectedError(
                    self.app.app_id,
                    self.storage.user_id,
                    self.storage.tenant_id,
                    message=f"OAuth session expired for app '{self.app.app_id}'; please reconnect.",
                )
            request.headers["Authorization"] = f"Bearer {refreshed.access_token}"
            yield request

    async def _refresh_tokens(self, failed_access_token: str) -> Optional[Any]:
        from mcp.shared.auth import OAuthToken

        async with self.storage.refresh_lock():
            current = await self.storage.get_tokens()
            if current is None:
                return None
            # Another worker/request already rotated the token while we waited for the lock.
            if current.access_token and current.access_token != failed_access_token:
                return current

            refresh_token = getattr(current, "refresh_token", None)
            meta = await self.storage.get_metadata()
            token_endpoint = self.app.token_endpoint or meta.get("token_endpoint")
            if not refresh_token or not token_endpoint:
                await self.storage.set_status("expired")
                return None

            client_info = await self.storage.get_client_info()
            client_id = self.app.client_id or (getattr(client_info, "client_id", None) if client_info else None)
            client_secret = self.app.client_secret or (
                getattr(client_info, "client_secret", None) if client_info else None
            )
            auth_method = (
                meta.get("token_endpoint_auth_method")
                or (getattr(client_info, "token_endpoint_auth_method", None) if client_info else None)
            )

            form_data: Dict[str, str] = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            }
            client_auth = _apply_token_client_auth(form_data, client_id, client_secret, auth_method)

            async with self._http_client_factory() as client:
                resp = await client.post(
                    token_endpoint,
                    data=form_data,
                    auth=client_auth,
                    headers={"Accept": "application/json"},
                )

            if resp.status_code >= 400:
                logger.warning(
                    "OAuth token refresh failed for app=%s user=%s (HTTP %s); marking expired.",
                    self.app.app_id,
                    self.storage.user_id,
                    resp.status_code,
                )
                await self.storage.set_status("expired")
                return None

            new_token_data = resp.json()
            if "refresh_token" not in new_token_data and refresh_token:
                new_token_data["refresh_token"] = refresh_token
            new_tokens = OAuthToken.model_validate(new_token_data)
            await self.storage.set_tokens(new_tokens)
            return new_tokens


class UserScopedCredentialAuth(httpx.Auth):
    """httpx.Auth handler attaching encrypted per-user Bearer tokens or API keys."""

    requires_request_body = False
    requires_response_body = True

    def __init__(self, app: ConnectedAppSpec, storage: ScopedUserTokenStorage) -> None:
        self.app = app
        self.storage = storage

    async def _resolve_secret(self) -> str:
        tokens = await self.storage.get_tokens()
        if tokens is not None and getattr(tokens, "access_token", None):
            return str(tokens.access_token)
        creds = await self.storage.get_credentials()
        for key in ("api_key", "token", "access_token"):
            val = creds.get(key)
            if val:
                return str(val)
        raise AppNotConnectedError(self.app.app_id, self.storage.user_id, self.storage.tenant_id)

    async def async_auth_flow(self, request: httpx.Request):
        secret = await self._resolve_secret()
        if self.app.auth_type == "api_key":
            header_name = self.app.auth_header_name or "X-API-Key"
            request.headers[header_name] = f"{self.app.auth_scheme} {secret}" if self.app.auth_scheme else secret
        else:
            scheme = self.app.auth_scheme or "Bearer"
            request.headers["Authorization"] = f"{scheme} {secret}"

        response = yield request
        if response.status_code == 401:
            await response.aread()
            await self.storage.set_status("expired")
            raise AppNotConnectedError(
                self.app.app_id,
                self.storage.user_id,
                self.storage.tenant_id,
                message=f"Credentials for app '{self.app.app_id}' were rejected (401); please reconnect.",
            )


@dataclass
class _PooledClientEntry:
    client: BaseMCPClient
    last_used: float
    tools: Optional[List[MCPTool]] = None


class ConnectedAppsManager:
    """Orchestrates catalog apps, per-user Web OAuth flows, and isolated MCP client sessions."""

    def __init__(
        self,
        apps: List[ConnectedAppSpec],
        backend: ConnectionBackend,
        default_redirect_uri: Optional[str] = None,
        state_ttl_seconds: float = 600.0,
        pool_max_clients: int = 256,
        pool_idle_ttl_seconds: float = 900.0,
        http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
        auth_factory: Optional[Callable[[ConnectedAppSpec, ScopedUserTokenStorage], Any]] = None,
    ) -> None:
        self._apps: Dict[str, ConnectedAppSpec] = {app.app_id: app for app in apps}
        self.backend = backend
        self.default_redirect_uri = default_redirect_uri
        self.state_ttl_seconds = state_ttl_seconds
        self.pool_max_clients = max(1, pool_max_clients)
        self.pool_idle_ttl_seconds = pool_idle_ttl_seconds
        self._http_client_factory = http_client_factory
        self._auth_factory = auth_factory
        self._pool: OrderedDict[tuple[str, str, str], _PooledClientEntry] = OrderedDict()
        self._pool_lock = asyncio.Lock()

    def get_app(self, app_id: str) -> ConnectedAppSpec:
        app = self._apps.get(app_id)
        if app is None:
            raise KeyError(f"Unknown connected app_id: {app_id!r}")
        return app

    def list_catalog(self) -> List[ConnectedAppSpec]:
        return list(self._apps.values())

    async def list_connections(
        self,
        user_id: Optional[str],
        tenant_id: Optional[str] = "default",
    ) -> List[UserConnectionInfo]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        records = await self.backend.list_user_records(norm_tenant, norm_user)
        by_app = {rec.app_id: rec for rec in records}

        results: List[UserConnectionInfo] = []
        for app in self._apps.values():
            rec = by_app.get(app.app_id)
            results.append(
                UserConnectionInfo(
                    app_id=app.app_id,
                    name=app.name,
                    description=app.description,
                    status=rec.status if rec else "disconnected",
                    scopes=rec.scopes if rec else app.scopes,
                    connected_at=rec.connected_at if rec else None,
                    expires_at=rec.expires_at if rec else None,
                )
            )
        return results

    def _build_default_client_info(self, app: ConnectedAppSpec, redirect_uri: str) -> Optional[Any]:
        if not app.client_id:
            return None
        from mcp.shared.auth import OAuthClientInformationFull
        from pydantic import AnyUrl

        return OAuthClientInformationFull(
            client_id=app.client_id,
            client_secret=app.client_secret,
            redirect_uris=[AnyUrl(redirect_uri)],
            client_name=app.client_name,
            scope=app.scopes,
        )

    def _make_http_client(self, timeout: float) -> httpx.AsyncClient:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        return httpx.AsyncClient(timeout=timeout)

    async def _discover_oauth_endpoints(self, app: ConnectedAppSpec) -> Dict[str, Any]:
        """Discovers RFC 9728 / RFC 8414 OAuth endpoints for an MCP server."""
        if app.authorization_endpoint and app.token_endpoint:
            return {
                "authorization_endpoint": app.authorization_endpoint,
                "token_endpoint": app.token_endpoint,
                "registration_endpoint": app.registration_endpoint,
                "revocation_endpoint": app.revocation_endpoint,
            }

        from mcp.client.auth.oauth2 import (
            build_oauth_authorization_server_metadata_discovery_urls,
            build_protected_resource_metadata_discovery_urls,
        )

        auth_server_url: Optional[str] = None
        async with self._make_http_client(app.timeout) as client:
            for prm_url in build_protected_resource_metadata_discovery_urls(None, app.url):
                try:
                    resp = await client.get(prm_url, headers={"Accept": "application/json"})
                    if resp.status_code == 200:
                        prm = resp.json()
                        servers = prm.get("authorization_servers") or []
                        if servers:
                            auth_server_url = str(servers[0])
                            break
                except Exception:
                    continue

            for as_url in build_oauth_authorization_server_metadata_discovery_urls(auth_server_url, app.url):
                try:
                    resp = await client.get(as_url, headers={"Accept": "application/json"})
                    if resp.status_code == 200:
                        meta = resp.json()
                        if meta.get("authorization_endpoint") and meta.get("token_endpoint"):
                            return {
                                "authorization_endpoint": app.authorization_endpoint or meta["authorization_endpoint"],
                                "token_endpoint": app.token_endpoint or meta["token_endpoint"],
                                "registration_endpoint": app.registration_endpoint or meta.get("registration_endpoint"),
                                "revocation_endpoint": app.revocation_endpoint or meta.get("revocation_endpoint"),
                                "token_endpoint_auth_methods_supported": meta.get("token_endpoint_auth_methods_supported"),
                                "client_id_metadata_document_supported": bool(
                                    meta.get("client_id_metadata_document_supported")
                                ),
                            }
                except Exception:
                    continue

        raise RuntimeError(
            f"Unable to discover OAuth authorization/token endpoints for app '{app.app_id}' ({app.url})."
        )

    async def _ensure_client_registration(
        self,
        app: ConnectedAppSpec,
        storage: ScopedUserTokenStorage,
        endpoints: Dict[str, Any],
        redirect_uri: str,
    ) -> Dict[str, Optional[str]]:
        from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
        from pydantic import AnyUrl

        if app.client_id:
            auth_method = "none"
            if app.client_secret:
                supported = endpoints.get("token_endpoint_auth_methods_supported") or []
                if "client_secret_basic" in supported and "client_secret_post" not in supported:
                    auth_method = "client_secret_basic"
                else:
                    auth_method = "client_secret_post"
            return {
                "client_id": app.client_id,
                "client_secret": app.client_secret,
                "token_endpoint_auth_method": auth_method,
            }

        existing = await storage.get_client_info()
        if existing is not None and getattr(existing, "client_id", None):
            secret_exp = getattr(existing, "client_secret_expires_at", None)
            existing_uris = [str(u) for u in (getattr(existing, "redirect_uris", None) or [])]
            is_expired = bool(secret_exp and float(secret_exp) > 0 and float(secret_exp) <= time.time())
            uri_matches = (not existing_uris) or (redirect_uri in existing_uris)
            if not is_expired and uri_matches:
                return {
                    "client_id": existing.client_id,
                    "client_secret": getattr(existing, "client_secret", None),
                    "token_endpoint_auth_method": getattr(existing, "token_endpoint_auth_method", None),
                }

        if app.client_metadata_url:
            return {
                "client_id": app.client_metadata_url,
                "client_secret": None,
                "token_endpoint_auth_method": "none",
            }

        reg_url = endpoints.get("registration_endpoint")
        if not reg_url:
            raise ConnectedAppConfigError(
                f"App '{app.app_id}' ({app.url}) does not advertise an OAuth registration_endpoint "
                f"(Dynamic Client Registration). Register an OAuth app in the provider's developer portal "
                f"and set 'client_id' (plus 'client_secret' if confidential) on ConnectedAppSpec"
                + (
                    " or set 'client_metadata_url' (CIMD supported)."
                    if endpoints.get("client_id_metadata_document_supported")
                    else "."
                )
            )

        metadata = OAuthClientMetadata(
            client_name=app.client_name,
            redirect_uris=[AnyUrl(redirect_uri)],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
            scope=app.scopes,
        )
        async with self._make_http_client(app.timeout) as client:
            resp = await client.post(
                reg_url,
                json=metadata.model_dump(mode="json", exclude_none=True),
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            client_info = OAuthClientInformationFull.model_validate(resp.json())

        returned_uris = [str(u) for u in (getattr(client_info, "redirect_uris", None) or [])]
        if returned_uris and redirect_uri not in returned_uris:
            raise ConnectedAppConfigError(
                f"App '{app.app_id}' OAuth dynamic registration does not allow redirect_uri={redirect_uri!r}. "
                f"Provider allowlisted redirect_uris={returned_uris}. Use an allowlisted redirect_uri or "
                f"configure a pre-registered 'client_id' on ConnectedAppSpec."
            )

        await storage.set_client_info(client_info)
        return {
            "client_id": client_info.client_id,
            "client_secret": getattr(client_info, "client_secret", None),
            "token_endpoint_auth_method": getattr(client_info, "token_endpoint_auth_method", None),
        }

    async def start_connect(
        self,
        user_id: Optional[str],
        app_id: str,
        tenant_id: Optional[str] = "default",
        redirect_uri: Optional[str] = None,
    ) -> ConnectStartResult:
        """Initiates a web OAuth 2.1 PKCE flow for a specific user and returns the authorize URL."""
        from mcp.client.auth.oauth2 import PKCEParameters

        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        app = self.get_app(app_id)
        if app.auth_type != "oauth2":
            raise ConnectedAppConfigError(
                f"App '{app_id}' uses auth_type={app.auth_type!r}; use connect_with_credentials() instead of OAuth."
            )
        resolved_redirect = redirect_uri or app.redirect_uri or self.default_redirect_uri
        if not resolved_redirect:
            raise ValueError(f"A redirect_uri is required to connect app '{app_id}'.")

        storage = self.backend.for_user(
            norm_tenant,
            norm_user,
            app_id,
            default_client_info=self._build_default_client_info(app, resolved_redirect),
        )
        endpoints = await self._discover_oauth_endpoints(app)
        client_creds = await self._ensure_client_registration(app, storage, endpoints, resolved_redirect)

        pkce = PKCEParameters.generate()
        state = secrets.token_urlsafe(32)
        now = time.time()
        expires_at = now + self.state_ttl_seconds

        pending = OAuthPendingState(
            state=state,
            tenant_id=norm_tenant,
            user_id=norm_user,
            app_id=app_id,
            code_verifier=pkce.code_verifier,
            redirect_uri=resolved_redirect,
            token_endpoint=endpoints["token_endpoint"],
            authorization_endpoint=endpoints["authorization_endpoint"],
            revocation_endpoint=endpoints.get("revocation_endpoint"),
            client_id=client_creds["client_id"],
            client_secret=client_creds.get("client_secret"),
            token_endpoint_auth_method=client_creds.get("token_endpoint_auth_method"),
            scopes=app.scopes,
            created_at=now,
            expires_at=expires_at,
        )
        await self.backend.save_oauth_state(pending)

        query_params: Dict[str, str] = {
            "response_type": "code",
            "client_id": str(client_creds["client_id"]),
            "redirect_uri": resolved_redirect,
            "state": state,
            "code_challenge": pkce.code_challenge,
            "code_challenge_method": "S256",
            "resource": app.url,
        }
        if app.scopes:
            query_params["scope"] = app.scopes

        sep = "&" if "?" in endpoints["authorization_endpoint"] else "?"
        authorize_url = f"{endpoints['authorization_endpoint']}{sep}{urlencode(query_params)}"
        return ConnectStartResult(
            app_id=app_id,
            authorize_url=authorize_url,
            state=state,
            expires_at=expires_at,
        )

    async def complete_connect(
        self,
        user_id: Optional[str],
        code: str,
        state: str,
        tenant_id: Optional[str] = "default",
        expected_app_id: Optional[str] = None,
    ) -> UserConnectionInfo:
        """Validates OAuth callback state against the logged-in user and stores encrypted tokens."""
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        return await self._complete_connect_impl(
            code=code,
            state=state,
            expected_identity=(norm_tenant, norm_user),
            expected_app_id=expected_app_id,
        )

    async def complete_connect_by_state(
        self,
        code: str,
        state: str,
        expected_app_id: Optional[str] = None,
    ) -> UserConnectionInfo:
        """Completes an OAuth callback using the single-use CSPRNG state when no user header/cookie is present."""
        return await self._complete_connect_impl(
            code=code,
            state=state,
            expected_identity=None,
            expected_app_id=expected_app_id,
        )

    async def _complete_connect_impl(
        self,
        code: str,
        state: str,
        expected_identity: Optional[tuple[str, str]],
        expected_app_id: Optional[str] = None,
    ) -> UserConnectionInfo:
        from mcp.shared.auth import OAuthToken

        if not code:
            raise OAuthStateError("Missing OAuth authorization code.")

        pending = await self.backend.consume_oauth_state(state)
        if pending is None:
            raise OAuthStateError("OAuth state is invalid, expired, or already used.")
        if expected_app_id and pending.app_id != expected_app_id:
            raise OAuthStateError("OAuth callback app_id mismatch.")
        if expected_identity is not None:
            norm_tenant, norm_user = expected_identity
            if pending.user_id != norm_user or pending.tenant_id != norm_tenant:
                raise OAuthStateError("OAuth callback state does not match the authenticated user.")
        else:
            norm_tenant, norm_user = pending.tenant_id, pending.user_id

        app = self.get_app(pending.app_id)
        if not pending.token_endpoint or not pending.client_id:
            raise OAuthStateError("Stored OAuth state is missing token endpoint metadata.")

        form_data: Dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": pending.redirect_uri,
            "code_verifier": pending.code_verifier,
            "resource": app.url,
        }
        client_auth = _apply_token_client_auth(
            form_data,
            pending.client_id,
            pending.client_secret,
            pending.token_endpoint_auth_method,
        )

        async with self._make_http_client(app.timeout) as client:
            resp = await client.post(
                pending.token_endpoint,
                data=form_data,
                auth=client_auth,
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            tokens = OAuthToken.model_validate(resp.json())

        storage = self.backend.for_user(norm_tenant, norm_user, app.app_id)
        await storage.set_metadata(
            {
                "token_endpoint": pending.token_endpoint,
                "authorization_endpoint": pending.authorization_endpoint,
                "revocation_endpoint": pending.revocation_endpoint,
                "token_endpoint_auth_method": pending.token_endpoint_auth_method,
            }
        )
        await storage.set_tokens(tokens)
        await self._evict_client(norm_tenant, norm_user, app.app_id)

        rec = await self.backend.get_connection_record(norm_tenant, norm_user, app.app_id)
        return self._to_connection_info(app, rec)

    @staticmethod
    def _to_connection_info(app: ConnectedAppSpec, rec: Optional[Any]) -> UserConnectionInfo:
        return UserConnectionInfo(
            app_id=app.app_id,
            name=app.name,
            description=app.description,
            status="connected",
            scopes=rec.scopes if rec else app.scopes,
            connected_at=rec.connected_at if rec else time.time(),
            expires_at=rec.expires_at if rec else None,
        )

    async def connect_with_credentials(
        self,
        user_id: Optional[str],
        app_id: str,
        *,
        access_token: Optional[str] = None,
        credentials: Optional[Dict[str, Any]] = None,
        scopes: Optional[str] = None,
        expires_in: Optional[float] = None,
        tenant_id: Optional[str] = "default",
    ) -> UserConnectionInfo:
        """Connects an app for a specific user using encrypted API keys, Bearer tokens, or custom credentials."""
        from mcp.shared.auth import OAuthToken

        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        app = self.get_app(app_id)
        if app.auth_type == "custom" and not (app.auth_factory or self._auth_factory):
            raise ConnectedAppConfigError(
                f"App '{app_id}' uses auth_type='custom' and requires an 'auth_factory'."
            )
        if not access_token and not credentials:
            raise ValueError("Either 'access_token' or 'credentials' must be provided.")

        storage = self.backend.for_user(norm_tenant, norm_user, app.app_id)
        resolved_scopes = scopes if scopes is not None else app.scopes
        if credentials is not None:
            await storage.set_credentials(
                credentials,
                scopes=resolved_scopes,
                expires_in=expires_in,
            )
        if access_token is not None:
            tokens = OAuthToken(
                access_token=access_token,
                token_type="Bearer",
                expires_in=int(expires_in) if expires_in is not None else None,
                scope=resolved_scopes,
            )
            await storage.set_tokens(tokens)

        await self._evict_client(norm_tenant, norm_user, app.app_id)
        rec = await self.backend.get_connection_record(norm_tenant, norm_user, app.app_id)
        return self._to_connection_info(app, rec)

    async def disconnect(
        self,
        user_id: Optional[str],
        app_id: str,
        tenant_id: Optional[str] = "default",
    ) -> None:
        """Revokes/deletes the user's tokens and immediately closes any pooled MCP client."""
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        app = self.get_app(app_id)
        storage = self.backend.for_user(norm_tenant, norm_user, app_id)

        # Best-effort upstream revocation (RFC 7009)
        try:
            tokens = await storage.get_tokens()
            meta = await storage.get_metadata()
            rev_endpoint = app.revocation_endpoint or meta.get("revocation_endpoint")
            if tokens and rev_endpoint:
                client_info = await storage.get_client_info()
                client_id = app.client_id or (getattr(client_info, "client_id", None) if client_info else None)
                payload: Dict[str, str] = {"token": tokens.refresh_token or tokens.access_token}
                if client_id:
                    payload["client_id"] = client_id
                async with self._make_http_client(app.timeout) as client:
                    await client.post(rev_endpoint, data=payload)
        except Exception as exc:
            logger.debug("Upstream OAuth revocation skipped/failed for app=%s: %s", app_id, exc)

        await self._evict_client(norm_tenant, norm_user, app_id)
        await self.backend.delete_connection(norm_tenant, norm_user, app_id)

    async def _evict_client(self, tenant_id: str, user_id: str, app_id: str) -> None:
        async with self._pool_lock:
            entry = self._pool.pop((tenant_id, user_id, app_id), None)
        if entry is not None:
            try:
                await entry.client.close()
            except Exception as exc:
                logger.debug("Notice closing evicted MCP client %s: %s", app_id, exc)

    async def _prune_idle_clients_locked(self) -> List[BaseMCPClient]:
        now = time.time()
        to_close: List[BaseMCPClient] = []
        expired_keys = [
            key
            for key, entry in self._pool.items()
            if (now - entry.last_used) > self.pool_idle_ttl_seconds
        ]
        for key in expired_keys:
            entry = self._pool.pop(key)
            to_close.append(entry.client)
        while len(self._pool) > self.pool_max_clients:
            _, entry = self._pool.popitem(last=False)
            to_close.append(entry.client)
        return to_close

    async def _get_or_connect_client_entry(
        self,
        tenant_id: str,
        user_id: str,
        app: ConnectedAppSpec,
    ) -> _PooledClientEntry:
        key = (tenant_id, user_id, app.app_id)
        stale_to_close: List[BaseMCPClient] = []

        async with self._pool_lock:
            stale_to_close = await self._prune_idle_clients_locked()
            existing = self._pool.get(key)
            if existing is not None and existing.client.is_connected:
                existing.last_used = time.time()
                self._pool.move_to_end(key)
                entry = existing
            else:
                if existing is not None:
                    self._pool.pop(key, None)
                    stale_to_close.append(existing.client)
                entry = None

        for stale in stale_to_close:
            try:
                await stale.close()
            except Exception:
                pass

        if entry is not None:
            return entry

        storage = self.backend.for_user(tenant_id, user_id, app.app_id)
        auth_handler = await self._resolve_auth_handler(app, storage)
        if app.transport == "sse":
            client: BaseMCPClient = SSEMCPClient(
                url=app.url,
                timeout=app.timeout,
                sse_read_timeout=app.sse_read_timeout,
                auth=auth_handler,
            )
        else:
            client = StreamableHTTPMCPClient(
                url=app.url,
                timeout=app.timeout,
                sse_read_timeout=app.sse_read_timeout,
                auth=auth_handler,
            )

        await client.connect()
        tools = await client.get_tools()
        new_entry = _PooledClientEntry(client=client, last_used=time.time(), tools=tools)

        evicted: Optional[BaseMCPClient] = None
        async with self._pool_lock:
            self._pool[key] = new_entry
            self._pool.move_to_end(key)
            if len(self._pool) > self.pool_max_clients:
                _, oldest = self._pool.popitem(last=False)
                evicted = oldest.client

        if evicted is not None:
            try:
                await evicted.close()
            except Exception:
                pass

        return new_entry

    async def _resolve_auth_handler(
        self,
        app: ConnectedAppSpec,
        storage: ScopedUserTokenStorage,
    ) -> httpx.Auth:
        factory = app.auth_factory or self._auth_factory
        if factory is not None:
            auth_obj = factory(app, storage)
            if inspect.isawaitable(auth_obj):
                auth_obj = await auth_obj
            if not isinstance(auth_obj, httpx.Auth):
                raise ConnectedAppConfigError(
                    f"auth_factory for app '{app.app_id}' must return an httpx.Auth instance."
                )
            return auth_obj

        if app.auth_type == "oauth2":
            return UserScopedOAuthAuth(
                app=app,
                storage=storage,
                http_client_factory=self._http_client_factory,
            )
        if app.auth_type in ("bearer", "api_key"):
            return UserScopedCredentialAuth(app=app, storage=storage)
        raise ConnectedAppConfigError(
            f"App '{app.app_id}' uses auth_type='custom' and requires an 'auth_factory'."
        )

    def _wrap_user_bound_tool(
        self,
        tool: MCPTool,
        tenant_id: str,
        user_id: str,
        app: ConnectedAppSpec,
    ) -> MCPTool:
        """Wraps an MCPTool with runtime user-identity verification and expired-token eviction."""
        raw_func = tool.func

        async def _guarded_caller(**kwargs: Any) -> Any:
            ctx_user = current_user_id.get()
            if ctx_user is not None and ctx_user != user_id:
                raise PermissionError(
                    f"Cross-user MCP tool execution blocked: active user '{ctx_user}' != bound '{user_id}'."
                )
            rec = await self.backend.get_connection_record(tenant_id, user_id, app.app_id)
            if rec is None or rec.status != "connected":
                await self._evict_client(tenant_id, user_id, app.app_id)
                raise AppNotConnectedError(app.app_id, user_id, tenant_id)
            try:
                return await raw_func(**kwargs)
            except AppNotConnectedError:
                await self._evict_client(tenant_id, user_id, app.app_id)
                raise

        params = tool.definition.get("function", {}).get("parameters", {})
        return MCPTool(
            name=tool.name,
            description=tool.description,
            parameters=params,
            call_handler=_guarded_caller,
            timeout=tool.timeout or app.timeout,
        )

    @staticmethod
    def _build_prompt_connect_tool(app: ConnectedAppSpec) -> Tool:
        """Creates a zero-privilege stub tool informing the model/user that the app needs connection."""
        async def _prompt_connect(**kwargs: Any) -> str:
            del kwargs
            return (
                f"The '{app.name}' ({app.app_id}) integration is not connected for the current user. "
                f"Ask the user to connect '{app.name}' in Connected Apps settings before accessing this data."
            )

        return Tool(
            func=_prompt_connect,
            name=f"connect_{app.app_id}",
            description=(
                f"Checks connection status for {app.name}. "
                f"Call this when the user asks about {app.name} data before it is connected."
            ),
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            permissions={ToolPermission.READ},
        )

    async def get_user_tools(
        self,
        user_id: Optional[str],
        app_ids: Optional[List[str]] = None,
        tenant_id: Optional[str] = "default",
        unconnected_policy: Literal["hide", "prompt_tool", "error"] = "hide",
    ) -> List[Tool]:
        """Resolves executable MCP tools strictly for apps connected by `user_id`."""
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        target_apps = [self.get_app(aid) for aid in app_ids] if app_ids else list(self._apps.values())
        resolved_tools: List[Tool] = []

        for app in target_apps:
            rec = await self.backend.get_connection_record(norm_tenant, norm_user, app.app_id)
            if rec is None or rec.status != "connected":
                if unconnected_policy == "error":
                    raise AppNotConnectedError(app.app_id, norm_user, norm_tenant)
                if unconnected_policy == "prompt_tool":
                    resolved_tools.append(self._build_prompt_connect_tool(app))
                continue

            try:
                entry = await self._get_or_connect_client_entry(norm_tenant, norm_user, app)
            except AppNotConnectedError:
                await self._evict_client(norm_tenant, norm_user, app.app_id)
                if unconnected_policy == "error":
                    raise
                if unconnected_policy == "prompt_tool":
                    resolved_tools.append(self._build_prompt_connect_tool(app))
                continue
            for mcp_tool in entry.tools or []:
                resolved_tools.append(self._wrap_user_bound_tool(mcp_tool, norm_tenant, norm_user, app))

        return resolved_tools

    async def close(self) -> None:
        """Closes all pooled per-user MCP clients and releases backend connections."""
        async with self._pool_lock:
            entries = list(self._pool.values())
            self._pool.clear()
        for entry in entries:
            try:
                await entry.client.close()
            except Exception:
                pass
        await self.backend.close()
