"""Encrypted, tenant- and user-scoped token and OAuth state storage for Connected Apps."""

from __future__ import annotations

import abc
import asyncio
import base64
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Protocol, Tuple, Union, runtime_checkable

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

ConnectionStatus = Literal["connected", "disconnected", "expired"]


def _require_identity(tenant_id: Optional[str], user_id: Optional[str], app_id: Optional[str] = None) -> Tuple[str, str]:
    """Enforces non-empty user_id and normalized tenant_id (fail-closed)."""
    if not user_id or not str(user_id).strip():
        raise PermissionError("Multi-tenant MCP access requires a verified non-empty user_id.")
    norm_tenant = (tenant_id or "default").strip()
    if not norm_tenant:
        raise PermissionError("Multi-tenant MCP access requires a non-empty tenant_id.")
    if app_id is not None and (not app_id or not str(app_id).strip()):
        raise ValueError("app_id must be a non-empty string.")
    return norm_tenant, str(user_id).strip()


@runtime_checkable
class EncryptorProtocol(Protocol):
    """Protocol for symmetric or KMS/Vault-backed payload encryption providers."""

    key_id: str

    def encrypt_dict(self, payload: Dict[str, Any]) -> str:
        """Serializes and encrypts a dictionary payload into ciphertext."""
        ...

    def decrypt_dict(self, ciphertext: str, key_id: Optional[str] = None) -> Dict[str, Any]:
        """Decrypts ciphertext (optionally keyed by `key_id`) back into a dictionary."""
        ...


class TokenEncryptor:
    """Authenticated symmetric encryptor (Fernet / AES-CBC+HMAC) with key-rotation support."""

    def __init__(
        self,
        key: Optional[Union[str, bytes]] = None,
        key_id: str = "v1",
        previous_keys: Optional[Dict[str, Union[str, bytes]]] = None,
    ) -> None:
        from cryptography.fernet import Fernet, MultiFernet

        resolved_key = key or os.getenv("ADK_TOKEN_ENCRYPTION_KEY")
        if not resolved_key:
            raise ValueError(
                "An encryption key is required for multi-tenant token storage. "
                "Pass `key` to TokenEncryptor or set ADK_TOKEN_ENCRYPTION_KEY "
                "(generate one with TokenEncryptor.generate_key())."
            )

        primary_bytes = resolved_key.encode("utf-8") if isinstance(resolved_key, str) else resolved_key
        fernets = [Fernet(primary_bytes)]
        self.key_id = key_id
        self._by_key_id: Dict[str, Fernet] = {key_id: fernets[0]}

        if previous_keys:
            for prev_id, prev_key in previous_keys.items():
                prev_bytes = prev_key.encode("utf-8") if isinstance(prev_key, str) else prev_key
                f_obj = Fernet(prev_bytes)
                fernets.append(f_obj)
                self._by_key_id[prev_id] = f_obj

        self._multi_fernet = MultiFernet(fernets)

    @staticmethod
    def generate_key() -> str:
        """Generates a URL-safe base64-encoded 32-byte Fernet encryption key."""
        from cryptography.fernet import Fernet

        return Fernet.generate_key().decode("utf-8")

    def encrypt_dict(self, payload: Dict[str, Any]) -> str:
        """Serializes and encrypts a dictionary payload into a base64 token string."""
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return self._multi_fernet.encrypt(raw).decode("utf-8")

    def decrypt_dict(self, ciphertext: str, key_id: Optional[str] = None) -> Dict[str, Any]:
        """Decrypts and deserializes an encrypted dictionary payload."""
        from cryptography.fernet import InvalidToken

        token_bytes = ciphertext.encode("utf-8")
        try:
            if key_id and key_id in self._by_key_id:
                raw = self._by_key_id[key_id].decrypt(token_bytes)
            else:
                raw = self._multi_fernet.decrypt(token_bytes)
        except InvalidToken as exc:
            raise ValueError(
                f"Failed to decrypt stored MCP OAuth payload (key_id={key_id!r}): "
                "ADK_TOKEN_ENCRYPTION_KEY does not match the key used when this record was written. "
                "Persist ADK_TOKEN_ENCRYPTION_KEY across server restarts (or supply previous_keys for rotation), "
                "or remove stale records and reconnect."
            ) from exc
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Decrypted token payload is not a JSON object.")
        return data

    def __repr__(self) -> str:
        return f"TokenEncryptor(key_id={self.key_id!r})"


class AESGCMEncryptor:
    """Authenticated AES-256-GCM AEAD encryptor implementing EncryptorProtocol with key rotation."""

    _PREFIX = "gcm1:"

    def __init__(
        self,
        key: Optional[Union[str, bytes]] = None,
        key_id: str = "gcm-v1",
        previous_keys: Optional[Dict[str, Union[str, bytes, EncryptorProtocol]]] = None,
    ) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        resolved_key = key or os.getenv("ADK_TOKEN_ENCRYPTION_KEY")
        if not resolved_key:
            raise ValueError(
                "An encryption key is required for AESGCMEncryptor. "
                "Pass `key` or set ADK_TOKEN_ENCRYPTION_KEY "
                "(generate one with AESGCMEncryptor.generate_key())."
            )

        self.key_id = key_id
        self._primary = AESGCM(self._decode_key(resolved_key))
        self._by_key_id: Dict[str, Any] = {key_id: self._primary}
        self._fallback_order: List[Tuple[str, Any]] = [(key_id, self._primary)]

        if previous_keys:
            for prev_id, prev_val in previous_keys.items():
                handler = prev_val if isinstance(prev_val, EncryptorProtocol) else AESGCM(self._decode_key(prev_val))
                self._by_key_id[prev_id] = handler
                self._fallback_order.append((prev_id, handler))

    @staticmethod
    def _decode_key(raw_key: Union[str, bytes]) -> bytes:
        if isinstance(raw_key, bytes) and len(raw_key) in (16, 24, 32):
            return raw_key
        key_str = raw_key.decode("ascii") if isinstance(raw_key, bytes) else str(raw_key).strip()
        try:
            decoded = base64.urlsafe_b64decode(key_str.encode("ascii"))
        except Exception as exc:
            raise ValueError("Invalid base64 encoding for AES-GCM encryption key.") from exc
        if len(decoded) not in (16, 24, 32):
            raise ValueError(f"AES-GCM key must decode to 16, 24, or 32 bytes (got {len(decoded)}).")
        return decoded

    @staticmethod
    def generate_key(bit_length: int = 256) -> str:
        """Generates a URL-safe base64-encoded AES-GCM key (256-bit by default)."""
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return base64.urlsafe_b64encode(AESGCM.generate_key(bit_length=bit_length)).decode("ascii")

    def encrypt_dict(self, payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        nonce = os.urandom(12)
        aad = self.key_id.encode("utf-8")
        ct = self._primary.encrypt(nonce, raw, aad)
        return self._PREFIX + base64.urlsafe_b64encode(nonce + ct).decode("ascii")

    def _decrypt_with_aesgcm(self, aesgcm: Any, ciphertext: str, key_id: str) -> Dict[str, Any]:
        if not ciphertext.startswith(self._PREFIX):
            raise ValueError("Ciphertext is not a valid AES-GCM ('gcm1:') envelope.")
        blob = base64.urlsafe_b64decode(ciphertext[len(self._PREFIX) :].encode("ascii"))
        if len(blob) < 28:
            raise ValueError("AES-GCM ciphertext payload is truncated.")
        nonce, ct = blob[:12], blob[12:]
        raw = aesgcm.decrypt(nonce, ct, key_id.encode("utf-8"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Decrypted token payload is not a JSON object.")
        return data

    def decrypt_dict(self, ciphertext: str, key_id: Optional[str] = None) -> Dict[str, Any]:
        from cryptography.exceptions import InvalidTag

        if key_id is not None:
            handler = self._by_key_id.get(key_id)
            if handler is None:
                raise ValueError(
                    f"Failed to decrypt stored MCP OAuth payload (key_id={key_id!r}): unknown key_id."
                )
            candidates = [(key_id, handler)]
        else:
            candidates = self._fallback_order
        last_exc: Optional[Exception] = None
        for cand_id, handler in candidates:
            try:
                if isinstance(handler, EncryptorProtocol):
                    return handler.decrypt_dict(ciphertext, key_id=cand_id)
                return self._decrypt_with_aesgcm(handler, ciphertext, cand_id)
            except (InvalidTag, ValueError, TypeError) as exc:
                last_exc = exc
                continue

        raise ValueError(
            f"Failed to decrypt stored MCP OAuth payload (key_id={key_id!r}): "
            "ADK_TOKEN_ENCRYPTION_KEY does not match the key used when this record was written."
        ) from last_exc

    def __repr__(self) -> str:
        return f"AESGCMEncryptor(key_id={self.key_id!r})"


class StoredConnectionRecord(BaseModel):
    """Public metadata for a user's external app connection (contains no secrets)."""

    tenant_id: str
    user_id: str
    app_id: str
    status: ConnectionStatus = "disconnected"
    scopes: Optional[str] = None
    connected_at: Optional[float] = None
    expires_at: Optional[float] = None
    updated_at: float = Field(default_factory=time.time)


class EncryptedConnectionEnvelope(BaseModel):
    """Encrypted persistence envelope passed to CustomConnectionStore (contains no plaintext secrets)."""

    tenant_id: str
    user_id: str
    app_id: str
    status: ConnectionStatus = "disconnected"
    encrypted_payload: str
    key_id: str = "v1"
    scopes: Optional[str] = None
    connected_at: Optional[float] = None
    expires_at: Optional[float] = None
    updated_at: float = Field(default_factory=time.time)

    def to_record(self) -> StoredConnectionRecord:
        """Converts envelope metadata to StoredConnectionRecord without decrypting payload."""
        return StoredConnectionRecord(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            app_id=self.app_id,
            status=self.status,
            scopes=self.scopes,
            connected_at=self.connected_at,
            expires_at=self.expires_at,
            updated_at=self.updated_at,
        )


class EncryptedOAuthStateEnvelope(BaseModel):
    """Encrypted short-lived OAuth PKCE state envelope for CustomConnectionStore."""

    state: str
    encrypted_payload: str
    key_id: str = "v1"
    expires_at: float


class OAuthPendingState(BaseModel):
    """Short-lived PKCE + CSRF state persisted between OAuth start and callback."""

    state: str
    tenant_id: str
    user_id: str
    app_id: str
    code_verifier: str
    redirect_uri: str
    token_endpoint: Optional[str] = None
    authorization_endpoint: Optional[str] = None
    revocation_endpoint: Optional[str] = None
    client_id: Optional[str] = None
    client_secret: Optional[str] = Field(default=None, repr=False)
    token_endpoint_auth_method: Optional[str] = None
    scopes: Optional[str] = None
    created_at: float = Field(default_factory=time.time)
    expires_at: float

    def __repr__(self) -> str:
        return (
            f"OAuthPendingState(tenant_id={self.tenant_id!r}, "
            f"user_id={self.user_id!r}, app_id={self.app_id!r})"
        )


class ScopedUserTokenStorage:
    """User- and app-scoped TokenStorage adapter compatible with mcp.client.auth.TokenStorage."""

    def __init__(
        self,
        backend: "ConnectionBackend",
        tenant_id: str,
        user_id: str,
        app_id: str,
        default_client_info: Optional[Any] = None,
    ) -> None:
        self.tenant_id, self.user_id = _require_identity(tenant_id, user_id, app_id)
        self.app_id = app_id.strip()
        self._backend = backend
        self._default_client_info = default_client_info

    async def get_tokens(self) -> Optional[Any]:
        from mcp.shared.auth import OAuthToken

        payload = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id)
        if not payload or payload.get("status") != "connected":
            return None
        token_data = payload.get("tokens")
        if not token_data:
            return None
        try:
            return OAuthToken.model_validate(token_data)
        except Exception as exc:
            logger.warning(
                "Invalid stored OAuth token for tenant=%s user=%s app=%s: %s",
                self.tenant_id,
                self.user_id,
                self.app_id,
                exc,
            )
            return None

    async def set_tokens(self, tokens: Any) -> None:
        token_dict = tokens.model_dump(mode="json") if hasattr(tokens, "model_dump") else dict(tokens)
        now = time.time()
        expires_in = token_dict.get("expires_in")
        expires_at = (now + float(expires_in)) if isinstance(expires_in, (int, float)) else None
        existing = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        existing["tokens"] = token_dict
        existing["status"] = "connected"
        existing.setdefault("connected_at", now)
        existing["expires_at"] = expires_at
        existing["updated_at"] = now
        if token_dict.get("scope"):
            existing["scopes"] = token_dict["scope"]
        await self._backend._write_secret_payload(self.tenant_id, self.user_id, self.app_id, existing)

    async def get_client_info(self) -> Optional[Any]:
        from mcp.shared.auth import OAuthClientInformationFull

        payload = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id)
        info_data = payload.get("client_info") if payload else None
        if info_data:
            try:
                return OAuthClientInformationFull.model_validate(info_data)
            except Exception as exc:
                logger.warning(
                    "Invalid stored client_info for tenant=%s user=%s app=%s: %s",
                    self.tenant_id,
                    self.user_id,
                    self.app_id,
                    exc,
                )
        return self._default_client_info

    async def set_client_info(self, client_info: Any) -> None:
        info_dict = client_info.model_dump(mode="json") if hasattr(client_info, "model_dump") else dict(client_info)
        now = time.time()
        existing = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        existing["client_info"] = info_dict
        existing.setdefault("status", "disconnected")
        existing["updated_at"] = now
        await self._backend._write_secret_payload(self.tenant_id, self.user_id, self.app_id, existing)

    async def set_status(self, status: ConnectionStatus) -> None:
        existing = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        existing["status"] = status
        existing["updated_at"] = time.time()
        if status != "connected":
            existing.pop("tokens", None)
            existing.pop("credentials", None)
        await self._backend._write_secret_payload(self.tenant_id, self.user_id, self.app_id, existing)

    async def get_credentials(self) -> Dict[str, Any]:
        """Returns custom encrypted per-user credentials when the app is connected."""
        payload = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id)
        if not payload or payload.get("status") != "connected":
            return {}
        return dict(payload.get("credentials") or {})

    async def set_credentials(
        self,
        credentials: Dict[str, Any],
        *,
        status: ConnectionStatus = "connected",
        scopes: Optional[str] = None,
        expires_in: Optional[float] = None,
    ) -> None:
        """Encrypts and persists arbitrary per-user credentials (API keys, custom tokens, signing keys)."""
        now = time.time()
        existing = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        existing["credentials"] = dict(credentials)
        existing["status"] = status
        existing.setdefault("connected_at", now)
        existing["expires_at"] = (now + float(expires_in)) if expires_in is not None else None
        existing["updated_at"] = now
        if scopes is not None:
            existing["scopes"] = scopes
        await self._backend._write_secret_payload(self.tenant_id, self.user_id, self.app_id, existing)

    async def get_metadata(self) -> Dict[str, Any]:
        payload = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        return dict(payload.get("oauth_meta") or {})

    async def set_metadata(self, meta: Dict[str, Any]) -> None:
        existing = await self._backend._read_secret_payload(self.tenant_id, self.user_id, self.app_id) or {}
        existing["oauth_meta"] = dict(meta)
        existing["updated_at"] = time.time()
        await self._backend._write_secret_payload(self.tenant_id, self.user_id, self.app_id, existing)

    @asynccontextmanager
    async def refresh_lock(self, timeout_seconds: float = 15.0) -> AsyncIterator[None]:
        async with self._backend.acquire_refresh_lock(
            self.tenant_id,
            self.user_id,
            self.app_id,
            timeout_seconds=timeout_seconds,
        ):
            yield

    def __repr__(self) -> str:
        return (
            f"ScopedUserTokenStorage(tenant_id={self.tenant_id!r}, "
            f"user_id={self.user_id!r}, app_id={self.app_id!r})"
        )


class ConnectionBackend(abc.ABC):
    """Abstract encrypted storage backend for multi-tenant Connected Apps."""

    def for_user(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
        default_client_info: Optional[Any] = None,
    ) -> ScopedUserTokenStorage:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        return ScopedUserTokenStorage(
            backend=self,
            tenant_id=norm_tenant,
            user_id=norm_user,
            app_id=app_id,
            default_client_info=default_client_info,
        )

    @abc.abstractmethod
    async def _read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    @abc.abstractmethod
    async def _write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        raise NotImplementedError

    async def read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        """Public alias to read and decrypt the stored secret payload for a user/app."""
        return await self._read_secret_payload(tenant_id, user_id, app_id)

    async def write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        """Public alias to encrypt and persist the secret payload for a user/app."""
        await self._write_secret_payload(tenant_id, user_id, app_id, payload)

    @abc.abstractmethod
    async def get_connection_record(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> Optional[StoredConnectionRecord]:
        raise NotImplementedError

    @abc.abstractmethod
    async def list_user_records(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
    ) -> List[StoredConnectionRecord]:
        raise NotImplementedError

    @abc.abstractmethod
    async def delete_connection(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def save_oauth_state(self, pending: OAuthPendingState) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def consume_oauth_state(self, state: str) -> Optional[OAuthPendingState]:
        raise NotImplementedError

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        del tenant_id, user_id, app_id, timeout_seconds
        yield

    async def close(self) -> None:
        """Releases underlying connection pools if applicable."""
        return None


class MemoryConnectionBackend(ConnectionBackend):
    """In-memory multi-tenant backend (with optional Fernet encryption) for tests and local dev."""

    def __init__(self, encryptor: Optional[EncryptorProtocol] = None) -> None:
        self._encryptor = encryptor
        self._connections: Dict[Tuple[str, str, str], str] = {}
        self._states: Dict[str, str] = {}
        self._locks: Dict[Tuple[str, str, str], asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()

    def _encode(self, payload: Dict[str, Any]) -> str:
        if self._encryptor is not None:
            return self._encryptor.encrypt_dict(payload)
        return json.dumps(payload)

    def _decode(self, raw: str) -> Dict[str, Any]:
        if self._encryptor is not None:
            return self._encryptor.decrypt_dict(raw)
        return json.loads(raw)

    def _get_key_lock(self, key: Tuple[str, str, str]) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def _read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        raw = self._connections.get((tenant_id, user_id, app_id))
        if raw is None:
            return None
        return self._decode(raw)

    async def _write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        self._connections[(tenant_id, user_id, app_id)] = self._encode(payload)

    async def get_connection_record(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> Optional[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        payload = await self._read_secret_payload(norm_tenant, norm_user, app_id)
        if not payload:
            return None
        return StoredConnectionRecord(
            tenant_id=norm_tenant,
            user_id=norm_user,
            app_id=app_id,
            status=payload.get("status", "disconnected"),
            scopes=payload.get("scopes"),
            connected_at=payload.get("connected_at"),
            expires_at=payload.get("expires_at"),
            updated_at=payload.get("updated_at", time.time()),
        )

    async def list_user_records(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
    ) -> List[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        results: List[StoredConnectionRecord] = []
        for (t_id, u_id, app_id), raw in list(self._connections.items()):
            if t_id == norm_tenant and u_id == norm_user:
                payload = self._decode(raw)
                results.append(
                    StoredConnectionRecord(
                        tenant_id=t_id,
                        user_id=u_id,
                        app_id=app_id,
                        status=payload.get("status", "disconnected"),
                        scopes=payload.get("scopes"),
                        connected_at=payload.get("connected_at"),
                        expires_at=payload.get("expires_at"),
                        updated_at=payload.get("updated_at", time.time()),
                    )
                )
        return results

    async def delete_connection(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> None:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        self._connections.pop((norm_tenant, norm_user, app_id), None)

    async def save_oauth_state(self, pending: OAuthPendingState) -> None:
        async with self._global_lock:
            self._states[pending.state] = self._encode(pending.model_dump(mode="json"))

    async def consume_oauth_state(self, state: str) -> Optional[OAuthPendingState]:
        async with self._global_lock:
            raw = self._states.pop(state, None)
        if raw is None:
            return None
        pending = OAuthPendingState.model_validate(self._decode(raw))
        if pending.expires_at < time.time():
            return None
        return pending

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        del timeout_seconds
        async with self._get_key_lock((tenant_id, user_id, app_id)):
            yield


class SQLAlchemyConnectionBackend(ConnectionBackend):
    """Encrypted SQLAlchemy (PostgreSQL / SQLite async) multi-tenant Connected Apps backend."""

    def __init__(
        self,
        database_url: str,
        encryptor: EncryptorProtocol,
        echo: bool = False,
    ) -> None:
        from sqlalchemy import Column, Float, String, Text, delete, select
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
        from sqlalchemy.orm import DeclarativeBase

        self.database_url = database_url
        self._encryptor = encryptor
        self._engine = create_async_engine(database_url, echo=echo)
        self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._local_locks: Dict[Tuple[str, str, str], asyncio.Lock] = {}

        class _Base(DeclarativeBase):
            pass

        class _ConnectionRow(_Base):
            __tablename__ = "mcp_user_connections"

            tenant_id = Column(String(128), primary_key=True)
            user_id = Column(String(256), primary_key=True)
            app_id = Column(String(128), primary_key=True)
            status = Column(String(32), nullable=False, default="disconnected")
            encrypted_payload = Column(Text, nullable=False)
            key_id = Column(String(64), nullable=False, default="v1")
            scopes = Column(Text, nullable=True)
            connected_at = Column(Float, nullable=True)
            expires_at = Column(Float, nullable=True)
            updated_at = Column(Float, nullable=False)

        class _OAuthStateRow(_Base):
            __tablename__ = "mcp_oauth_states"

            state = Column(String(256), primary_key=True)
            encrypted_payload = Column(Text, nullable=False)
            key_id = Column(String(64), nullable=False, default="v1")
            expires_at = Column(Float, nullable=False)

        self._Base = _Base
        self._ConnectionRow = _ConnectionRow
        self._OAuthStateRow = _OAuthStateRow
        self._select = select
        self._delete = delete

    async def init_db(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            async with self._engine.begin() as conn:
                await conn.run_sync(self._Base.metadata.create_all)
            self._initialized = True

    async def _read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        await self.init_db()
        async with self._session_factory() as session:
            stmt = self._select(self._ConnectionRow).where(
                self._ConnectionRow.tenant_id == tenant_id,
                self._ConnectionRow.user_id == user_id,
                self._ConnectionRow.app_id == app_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            return self._encryptor.decrypt_dict(row.encrypted_payload, key_id=row.key_id)

    async def _write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        await self.init_db()
        ciphertext = self._encryptor.encrypt_dict(payload)
        now = float(payload.get("updated_at") or time.time())
        async with self._session_factory() as session:
            async with session.begin():
                stmt = self._select(self._ConnectionRow).where(
                    self._ConnectionRow.tenant_id == tenant_id,
                    self._ConnectionRow.user_id == user_id,
                    self._ConnectionRow.app_id == app_id,
                )
                if self._engine.dialect.name != "sqlite":
                    stmt = stmt.with_for_update()
                row = (await session.execute(stmt)).scalar_one_or_none()
                if row is None:
                    row = self._ConnectionRow(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        app_id=app_id,
                        status=payload.get("status", "disconnected"),
                        encrypted_payload=ciphertext,
                        key_id=self._encryptor.key_id,
                        scopes=payload.get("scopes"),
                        connected_at=payload.get("connected_at"),
                        expires_at=payload.get("expires_at"),
                        updated_at=now,
                    )
                    session.add(row)
                else:
                    row.status = payload.get("status", row.status)
                    row.encrypted_payload = ciphertext
                    row.key_id = self._encryptor.key_id
                    row.scopes = payload.get("scopes")
                    row.connected_at = payload.get("connected_at")
                    row.expires_at = payload.get("expires_at")
                    row.updated_at = now

    async def get_connection_record(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> Optional[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        await self.init_db()
        async with self._session_factory() as session:
            stmt = self._select(self._ConnectionRow).where(
                self._ConnectionRow.tenant_id == norm_tenant,
                self._ConnectionRow.user_id == norm_user,
                self._ConnectionRow.app_id == app_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            return StoredConnectionRecord(
                tenant_id=row.tenant_id,
                user_id=row.user_id,
                app_id=row.app_id,
                status=row.status,  # type: ignore[arg-type]
                scopes=row.scopes,
                connected_at=row.connected_at,
                expires_at=row.expires_at,
                updated_at=row.updated_at,
            )

    async def list_user_records(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
    ) -> List[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        await self.init_db()
        async with self._session_factory() as session:
            stmt = self._select(self._ConnectionRow).where(
                self._ConnectionRow.tenant_id == norm_tenant,
                self._ConnectionRow.user_id == norm_user,
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [
                StoredConnectionRecord(
                    tenant_id=r.tenant_id,
                    user_id=r.user_id,
                    app_id=r.app_id,
                    status=r.status,  # type: ignore[arg-type]
                    scopes=r.scopes,
                    connected_at=r.connected_at,
                    expires_at=r.expires_at,
                    updated_at=r.updated_at,
                )
                for r in rows
            ]

    async def delete_connection(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> None:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        await self.init_db()
        async with self._session_factory() as session:
            async with session.begin():
                stmt = self._delete(self._ConnectionRow).where(
                    self._ConnectionRow.tenant_id == norm_tenant,
                    self._ConnectionRow.user_id == norm_user,
                    self._ConnectionRow.app_id == app_id,
                )
                await session.execute(stmt)

    async def save_oauth_state(self, pending: OAuthPendingState) -> None:
        await self.init_db()
        ciphertext = self._encryptor.encrypt_dict(pending.model_dump(mode="json"))
        async with self._session_factory() as session:
            async with session.begin():
                # Opportunistically prune expired states
                await session.execute(
                    self._delete(self._OAuthStateRow).where(self._OAuthStateRow.expires_at < time.time())
                )
                row = self._OAuthStateRow(
                    state=pending.state,
                    encrypted_payload=ciphertext,
                    key_id=self._encryptor.key_id,
                    expires_at=pending.expires_at,
                )
                await session.merge(row)

    async def consume_oauth_state(self, state: str) -> Optional[OAuthPendingState]:
        await self.init_db()
        async with self._session_factory() as session:
            async with session.begin():
                stmt = self._select(self._OAuthStateRow).where(self._OAuthStateRow.state == state)
                if self._engine.dialect.name != "sqlite":
                    stmt = stmt.with_for_update()
                row = (await session.execute(stmt)).scalar_one_or_none()
                if row is None:
                    return None
                await session.delete(row)
                if row.expires_at < time.time():
                    return None
                data = self._encryptor.decrypt_dict(row.encrypted_payload, key_id=row.key_id)
                return OAuthPendingState.model_validate(data)

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        del timeout_seconds
        key = (tenant_id, user_id, app_id)
        lock = self._local_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._local_locks[key] = lock
        async with lock:
            yield

    async def close(self) -> None:
        await self._engine.dispose()


class RedisConnectionBackend(ConnectionBackend):
    """Encrypted Redis multi-tenant Connected Apps backend with distributed refresh locking."""

    _RELEASE_LOCK_LUA = (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('del', KEYS[1]) else return 0 end"
    )

    def __init__(
        self,
        redis_client_or_url: Union[str, Any],
        encryptor: EncryptorProtocol,
        key_prefix: str = "adk:mcp",
        connection_ttl_seconds: Optional[int] = None,
    ) -> None:
        import redis.asyncio as aioredis

        self._owns_client = isinstance(redis_client_or_url, str)
        self._redis = (
            aioredis.from_url(redis_client_or_url, decode_responses=True)
            if isinstance(redis_client_or_url, str)
            else redis_client_or_url
        )
        self._encryptor = encryptor
        self._prefix = key_prefix.rstrip(":")
        self._connection_ttl = connection_ttl_seconds

    def _conn_key(self, tenant_id: str, user_id: str, app_id: str) -> str:
        return f"{self._prefix}:conn:{tenant_id}:{user_id}:{app_id}"

    def _user_apps_key(self, tenant_id: str, user_id: str) -> str:
        return f"{self._prefix}:user_apps:{tenant_id}:{user_id}"

    def _state_key(self, state: str) -> str:
        return f"{self._prefix}:oauth_state:{state}"

    def _lock_key(self, tenant_id: str, user_id: str, app_id: str) -> str:
        return f"{self._prefix}:lock:{tenant_id}:{user_id}:{app_id}"

    async def _read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        raw = await self._redis.get(self._conn_key(tenant_id, user_id, app_id))
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        envelope = json.loads(raw)
        return self._encryptor.decrypt_dict(envelope["c"], key_id=envelope.get("k"))

    async def _write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        ciphertext = self._encryptor.encrypt_dict(payload)
        envelope = json.dumps({"k": self._encryptor.key_id, "c": ciphertext})
        conn_key = self._conn_key(tenant_id, user_id, app_id)
        apps_key = self._user_apps_key(tenant_id, user_id)
        if self._connection_ttl:
            await self._redis.set(conn_key, envelope, ex=self._connection_ttl)
        else:
            await self._redis.set(conn_key, envelope)
        await self._redis.sadd(apps_key, app_id)

    async def get_connection_record(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> Optional[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        payload = await self._read_secret_payload(norm_tenant, norm_user, app_id)
        if not payload:
            return None
        return StoredConnectionRecord(
            tenant_id=norm_tenant,
            user_id=norm_user,
            app_id=app_id,
            status=payload.get("status", "disconnected"),
            scopes=payload.get("scopes"),
            connected_at=payload.get("connected_at"),
            expires_at=payload.get("expires_at"),
            updated_at=payload.get("updated_at", time.time()),
        )

    async def list_user_records(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
    ) -> List[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        members = await self._redis.smembers(self._user_apps_key(norm_tenant, norm_user))
        records: List[StoredConnectionRecord] = []
        for raw_app in members:
            app_id = raw_app.decode("utf-8") if isinstance(raw_app, bytes) else str(raw_app)
            rec = await self.get_connection_record(norm_tenant, norm_user, app_id)
            if rec is not None:
                records.append(rec)
        return records

    async def delete_connection(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> None:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        await self._redis.delete(self._conn_key(norm_tenant, norm_user, app_id))
        await self._redis.srem(self._user_apps_key(norm_tenant, norm_user), app_id)

    async def save_oauth_state(self, pending: OAuthPendingState) -> None:
        ttl = max(1, int(pending.expires_at - time.time()))
        ciphertext = self._encryptor.encrypt_dict(pending.model_dump(mode="json"))
        envelope = json.dumps({"k": self._encryptor.key_id, "c": ciphertext})
        await self._redis.set(self._state_key(pending.state), envelope, ex=ttl)

    async def consume_oauth_state(self, state: str) -> Optional[OAuthPendingState]:
        key = self._state_key(state)
        if hasattr(self._redis, "getdel"):
            raw = await self._redis.getdel(key)
        else:
            async with self._redis.pipeline() as pipe:
                pipe.get(key)
                pipe.delete(key)
                raw, _ = await pipe.execute()
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        envelope = json.loads(raw)
        data = self._encryptor.decrypt_dict(envelope["c"], key_id=envelope.get("k"))
        pending = OAuthPendingState.model_validate(data)
        if pending.expires_at < time.time():
            return None
        return pending

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        lock_key = self._lock_key(tenant_id, user_id, app_id)
        lock_token = uuid.uuid4().hex
        ttl_ms = max(1000, int(timeout_seconds * 1000))
        deadline = time.monotonic() + timeout_seconds

        acquired = False
        while time.monotonic() < deadline:
            if await self._redis.set(lock_key, lock_token, nx=True, px=ttl_ms):
                acquired = True
                break
            await asyncio.sleep(0.05)

        if not acquired:
            raise TimeoutError(f"Timed out acquiring OAuth refresh lock for {tenant_id}:{user_id}:{app_id}")
        try:
            yield
        finally:
            try:
                await self._redis.eval(self._RELEASE_LOCK_LUA, 1, lock_key, lock_token)
            except Exception as exc:
                logger.debug("Redis lock release notice for %s: %s", lock_key, exc)

    async def close(self) -> None:
        if self._owns_client and hasattr(self._redis, "aclose"):
            await self._redis.aclose()


class CustomConnectionStore(abc.ABC):
    """Public storage contract for plugging any custom database or API into ConnectedAppsManager.

    Implementations store and retrieve opaque `EncryptedConnectionEnvelope` records—plaintext
    OAuth tokens and secrets are encrypted beforehand by `EncryptedConnectionBackend`.
    """

    @abc.abstractmethod
    async def get_connection_envelope(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
    ) -> Optional[EncryptedConnectionEnvelope]:
        """Returns the stored encrypted envelope for `(tenant_id, user_id, app_id)`, or None."""
        raise NotImplementedError

    @abc.abstractmethod
    async def put_connection_envelope(self, envelope: EncryptedConnectionEnvelope) -> None:
        """Upserts an encrypted connection envelope keyed by `(tenant_id, user_id, app_id)`."""
        raise NotImplementedError

    @abc.abstractmethod
    async def list_connection_envelopes(
        self,
        tenant_id: str,
        user_id: str,
    ) -> List[EncryptedConnectionEnvelope]:
        """Lists all stored encrypted envelopes for `(tenant_id, user_id)`."""
        raise NotImplementedError

    @abc.abstractmethod
    async def delete_connection_envelope(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
    ) -> None:
        """Deletes the connection envelope for `(tenant_id, user_id, app_id)` if present."""
        raise NotImplementedError

    async def save_state_envelope(self, envelope: EncryptedOAuthStateEnvelope) -> None:
        """Optional hook to persist short-lived encrypted OAuth PKCE state in the custom store."""
        raise NotImplementedError

    async def consume_state_envelope(self, state: str) -> Optional[EncryptedOAuthStateEnvelope]:
        """Optional hook to atomically fetch and delete an encrypted OAuth PKCE state envelope."""
        raise NotImplementedError

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        """Optional hook to provide a distributed lock for token refresh."""
        del tenant_id, user_id, app_id, timeout_seconds
        yield

    async def close(self) -> None:
        """Optional cleanup hook called when ConnectedAppsManager closes."""
        return None


class EncryptedConnectionBackend(ConnectionBackend):
    """Wraps a CustomConnectionStore with automatic encryption, key rotation, OAuth state, and locking."""

    def __init__(
        self,
        store: CustomConnectionStore,
        encryptor: Optional[EncryptorProtocol] = None,
        *,
        state_backend: Optional[ConnectionBackend] = None,
    ) -> None:
        has_save_state = type(store).save_state_envelope is not CustomConnectionStore.save_state_envelope
        has_consume_state = type(store).consume_state_envelope is not CustomConnectionStore.consume_state_envelope
        if has_save_state != has_consume_state:
            raise TypeError(
                "CustomConnectionStore must override both save_state_envelope and consume_state_envelope together."
            )

        self._store = store
        self._encryptor: EncryptorProtocol = encryptor if encryptor is not None else TokenEncryptor()
        self._state_backend = state_backend
        self._store_handles_states = has_save_state and has_consume_state
        self._store_handles_locks = type(store).acquire_refresh_lock is not CustomConnectionStore.acquire_refresh_lock
        self._states: Dict[str, EncryptedOAuthStateEnvelope] = {}
        self._state_lock = asyncio.Lock()
        self._local_locks: Dict[Tuple[str, str, str], asyncio.Lock] = {}

    def _get_local_lock(self, key: Tuple[str, str, str]) -> asyncio.Lock:
        lock = self._local_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._local_locks[key] = lock
        return lock

    async def _read_secret_payload(self, tenant_id: str, user_id: str, app_id: str) -> Optional[Dict[str, Any]]:
        envelope = await self._store.get_connection_envelope(tenant_id, user_id, app_id)
        if envelope is None:
            return None
        return self._encryptor.decrypt_dict(envelope.encrypted_payload, key_id=envelope.key_id)

    async def _write_secret_payload(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        payload: Dict[str, Any],
    ) -> None:
        ciphertext = self._encryptor.encrypt_dict(payload)
        envelope = EncryptedConnectionEnvelope(
            tenant_id=tenant_id,
            user_id=user_id,
            app_id=app_id,
            status=payload.get("status", "disconnected"),
            encrypted_payload=ciphertext,
            key_id=self._encryptor.key_id,
            scopes=payload.get("scopes"),
            connected_at=payload.get("connected_at"),
            expires_at=payload.get("expires_at"),
            updated_at=float(payload.get("updated_at") or time.time()),
        )
        await self._store.put_connection_envelope(envelope)

    async def get_connection_record(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> Optional[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        envelope = await self._store.get_connection_envelope(norm_tenant, norm_user, app_id)
        return envelope.to_record() if envelope is not None else None

    async def list_user_records(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
    ) -> List[StoredConnectionRecord]:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id)
        envelopes = await self._store.list_connection_envelopes(norm_tenant, norm_user)
        return [env.to_record() for env in envelopes]

    async def delete_connection(
        self,
        tenant_id: Optional[str],
        user_id: Optional[str],
        app_id: str,
    ) -> None:
        norm_tenant, norm_user = _require_identity(tenant_id, user_id, app_id)
        await self._store.delete_connection_envelope(norm_tenant, norm_user, app_id)

    async def save_oauth_state(self, pending: OAuthPendingState) -> None:
        if self._state_backend is not None:
            await self._state_backend.save_oauth_state(pending)
            return

        envelope = EncryptedOAuthStateEnvelope(
            state=pending.state,
            encrypted_payload=self._encryptor.encrypt_dict(pending.model_dump(mode="json")),
            key_id=self._encryptor.key_id,
            expires_at=pending.expires_at,
        )
        if self._store_handles_states:
            await self._store.save_state_envelope(envelope)
            return

        now = time.time()
        async with self._state_lock:
            expired = [k for k, v in self._states.items() if v.expires_at < now]
            for k in expired:
                self._states.pop(k, None)
            self._states[pending.state] = envelope

    async def consume_oauth_state(self, state: str) -> Optional[OAuthPendingState]:
        if self._state_backend is not None:
            return await self._state_backend.consume_oauth_state(state)

        if self._store_handles_states:
            envelope = await self._store.consume_state_envelope(state)
        else:
            async with self._state_lock:
                envelope = self._states.pop(state, None)

        if envelope is None or envelope.expires_at < time.time():
            return None
        data = self._encryptor.decrypt_dict(envelope.encrypted_payload, key_id=envelope.key_id)
        return OAuthPendingState.model_validate(data)

    @asynccontextmanager
    async def acquire_refresh_lock(
        self,
        tenant_id: str,
        user_id: str,
        app_id: str,
        timeout_seconds: float = 15.0,
    ) -> AsyncIterator[None]:
        if self._state_backend is not None:
            async with self._state_backend.acquire_refresh_lock(
                tenant_id, user_id, app_id, timeout_seconds=timeout_seconds
            ):
                yield
            return

        if self._store_handles_locks:
            async with self._store.acquire_refresh_lock(
                tenant_id, user_id, app_id, timeout_seconds=timeout_seconds
            ):
                yield
            return

        async with self._get_local_lock((tenant_id, user_id, app_id)):
            yield

    async def close(self) -> None:
        await self._store.close()
        if self._state_backend is not None:
            await self._state_backend.close()
