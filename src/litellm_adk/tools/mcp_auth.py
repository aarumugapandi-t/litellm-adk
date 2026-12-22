"""OAuth 2.1 authentication, token persistence, and loopback callback support for MCP clients."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import os
import socket
import tempfile
import webbrowser
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Literal, Optional, Tuple, Union
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_DEFAULT_STORAGE_DIR = Path.home() / ".litellm_adk" / "mcp_oauth"


def _canonical_server_key(server_url: str) -> str:
    """Normalizes an MCP server URL into a deterministic filesystem-safe SHA-256 prefix."""
    parsed = urlsplit(server_url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    normalized = f"{scheme}://{netloc}{path}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def _pick_free_loopback_port(preferred_port: int = 0) -> int:
    """Selects an available TCP port bound to 127.0.0.1."""
    if preferred_port > 0:
        return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_loopback_port_available(port: int) -> bool:
    """Returns True if 127.0.0.1:<port> can currently be bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _restrict_permissions(path: Path, is_dir: bool = False) -> None:
    """Applies owner-only permissions on POSIX systems; best-effort elsewhere."""
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except OSError:
        # Windows / restricted filesystems may ignore POSIX mode bits.
        pass


class MCPOAuthConfig(BaseModel):
    """Configuration for MCP OAuth 2.1 PKCE authentication."""

    scopes: Optional[str] = Field(
        default=None,
        description="Space-delimited OAuth 2.1 scopes to request.",
    )
    client_name: str = Field(
        default="LiteLLM ADK MCP Client",
        description="Client name advertised during Dynamic Client Registration (RFC 7591).",
    )
    redirect_port: int = Field(
        default=0,
        ge=0,
        le=65535,
        description="Local loopback port for OAuth redirect URI (0 picks an ephemeral free port).",
    )
    redirect_host: Literal["127.0.0.1", "localhost"] = Field(
        default="127.0.0.1",
        description="Loopback host used in redirect_uri ('127.0.0.1' or 'localhost').",
    )
    callback_path: str = Field(
        default="/oauth/callback",
        description="Path on 127.0.0.1 receiving the OAuth authorization code callback.",
    )
    token_storage: Literal["file", "memory"] = Field(
        default="file",
        description="Token persistence backend: 'file' (disk cache) or 'memory' (ephemeral).",
    )
    storage_dir: Optional[str] = Field(
        default=None,
        description="Directory for persistent OAuth token files (defaults to ~/.litellm_adk/mcp_oauth).",
    )
    timeout: float = Field(
        default=300.0,
        gt=0,
        description="Maximum seconds to wait for browser OAuth authorization completion.",
    )
    open_browser: bool = Field(
        default=True,
        description="Automatically open the system browser for OAuth authorization URLs.",
    )
    client_id: Optional[str] = Field(
        default=None,
        description="Optional pre-registered OAuth client_id (skips Dynamic Client Registration).",
    )
    client_secret: Optional[str] = Field(
        default=None,
        repr=False,
        description="Optional pre-registered OAuth client_secret.",
    )
    client_metadata_url: Optional[str] = Field(
        default=None,
        description="Optional HTTPS URL-based client metadata document (CIMD).",
    )
    redirect_handler: Optional[Callable[[str], Awaitable[None]]] = Field(
        default=None,
        description="Optional async callback overriding browser redirect handling.",
    )
    callback_handler: Optional[Callable[[], Awaitable[Tuple[str, Optional[str]]]]] = Field(
        default=None,
        description="Optional async callback returning (authorization_code, state).",
    )

    def __repr__(self) -> str:
        secret_mask = "***" if self.client_secret else None
        return (
            f"MCPOAuthConfig(client_name={self.client_name!r}, "
            f"token_storage={self.token_storage!r}, "
            f"redirect_port={self.redirect_port}, "
            f"client_id={self.client_id!r}, "
            f"client_secret={secret_mask!r})"
        )


class InMemoryTokenStorage:
    """Thread/async-safe ephemeral OAuth token storage implementing mcp.client.auth.TokenStorage."""

    def __init__(
        self,
        tokens: Optional[Any] = None,
        client_info: Optional[Any] = None,
    ) -> None:
        self._tokens = tokens
        self._client_info = client_info
        self._lock = asyncio.Lock()

    async def get_tokens(self) -> Optional[Any]:
        async with self._lock:
            return self._tokens

    async def set_tokens(self, tokens: Any) -> None:
        async with self._lock:
            self._tokens = tokens

    async def get_client_info(self) -> Optional[Any]:
        async with self._lock:
            return self._client_info

    async def set_client_info(self, client_info: Any) -> None:
        async with self._lock:
            self._client_info = client_info

    def __repr__(self) -> str:
        return (
            f"InMemoryTokenStorage(has_tokens={self._tokens is not None}, "
            f"has_client_info={self._client_info is not None})"
        )


class FileTokenStorage:
    """Persistent, atomic, per-server JSON OAuth token storage implementing mcp.client.auth.TokenStorage."""

    def __init__(
        self,
        server_url: str,
        storage_dir: Optional[Union[str, os.PathLike[str]]] = None,
        default_client_info: Optional[Any] = None,
    ) -> None:
        self.server_url = server_url
        self.storage_dir = Path(storage_dir) if storage_dir else _DEFAULT_STORAGE_DIR
        self.file_path = self.storage_dir / f"{_canonical_server_key(server_url)}.json"
        self._default_client_info = default_client_info
        self._lock = asyncio.Lock()

    def _read_payload_sync(self) -> Dict[str, Any]:
        if not self.file_path.exists():
            return {}
        try:
            raw = self.file_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to read MCP OAuth cache at %s (%s); starting fresh.", self.file_path, exc)
            return {}

    def _write_payload_sync(self, payload: Dict[str, Any]) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        _restrict_permissions(self.storage_dir, is_dir=True)

        serialized = json.dumps(payload, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".oauth_",
            suffix=".tmp",
            dir=str(self.storage_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            _restrict_permissions(tmp_path, is_dir=False)
            os.replace(tmp_path, self.file_path)
            _restrict_permissions(self.file_path, is_dir=False)
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def get_saved_redirect_port_sync(self) -> Optional[int]:
        """Returns the loopback port saved in cached client_info, if any."""
        payload = self._read_payload_sync()
        client_info = payload.get("client_info")
        if not isinstance(client_info, dict):
            return None
        redirect_uris = client_info.get("redirect_uris")
        if not isinstance(redirect_uris, list) or not redirect_uris:
            return None
        parsed = urlsplit(str(redirect_uris[0]))
        if parsed.hostname in ("127.0.0.1", "localhost") and parsed.port:
            return int(parsed.port)
        return None

    async def get_tokens(self) -> Optional[Any]:
        from mcp.shared.auth import OAuthToken

        async with self._lock:
            payload = self._read_payload_sync()
            token_data = payload.get("tokens")
            if not token_data:
                return None
            try:
                return OAuthToken.model_validate(token_data)
            except Exception as exc:
                logger.warning("Invalid cached OAuth token for %s: %s", self.server_url, exc)
                return None

    async def set_tokens(self, tokens: Any) -> None:
        async with self._lock:
            payload = self._read_payload_sync()
            payload["server_url"] = self.server_url
            payload["tokens"] = tokens.model_dump(mode="json") if hasattr(tokens, "model_dump") else tokens
            self._write_payload_sync(payload)

    async def get_client_info(self) -> Optional[Any]:
        from mcp.shared.auth import OAuthClientInformationFull

        async with self._lock:
            payload = self._read_payload_sync()
            info_data = payload.get("client_info")
            if info_data:
                try:
                    return OAuthClientInformationFull.model_validate(info_data)
                except Exception as exc:
                    logger.warning("Invalid cached OAuth client_info for %s: %s", self.server_url, exc)
            return self._default_client_info

    async def set_client_info(self, client_info: Any) -> None:
        async with self._lock:
            payload = self._read_payload_sync()
            payload["server_url"] = self.server_url
            payload["client_info"] = (
                client_info.model_dump(mode="json")
                if hasattr(client_info, "model_dump")
                else client_info
            )
            self._write_payload_sync(payload)

    async def clear(self) -> None:
        """Deletes persisted OAuth tokens and client registration for this server."""
        async with self._lock:
            if self.file_path.exists():
                self.file_path.unlink()

    def __repr__(self) -> str:
        return f"FileTokenStorage(server_url={self.server_url!r}, file_path={str(self.file_path)!r})"


class LoopbackOAuthServer:
    """Ephemeral 127.0.0.1 HTTP server capturing OAuth 2.1 authorization callbacks."""

    def __init__(
        self,
        port: int = 0,
        callback_path: str = "/oauth/callback",
        timeout: float = 300.0,
        host: Literal["127.0.0.1", "localhost"] = "127.0.0.1",
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("LoopbackOAuthServer host must be '127.0.0.1' or 'localhost'.")
        self.port = _pick_free_loopback_port(port)
        self.host = host
        self.callback_path = callback_path if callback_path.startswith("/") else f"/{callback_path}"
        self.timeout = timeout
        self._server: Optional[asyncio.AbstractServer] = None
        self._result_future: Optional[asyncio.Future[Tuple[str, Optional[str]]]] = None

    @property
    def redirect_uri(self) -> str:
        return f"http://{self.host}:{self.port}{self.callback_path}"

    async def start(self) -> None:
        """Starts listening on loopback if not already active."""
        if self._server is not None:
            return
        loop = asyncio.get_running_loop()
        self._result_future = loop.create_future()
        bind_hosts: Union[str, list[str]] = ["127.0.0.1", "::1"] if self.host == "localhost" else "127.0.0.1"
        try:
            self._server = await asyncio.start_server(
                self._handle_connection,
                host=bind_hosts,
                port=self.port,
                reuse_address=True,
            )
        except OSError:
            self._server = await asyncio.start_server(
                self._handle_connection,
                host="127.0.0.1",
                port=self.port,
                reuse_address=True,
            )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        """Stops the loopback HTTP server and releases its socket."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def wait_for_callback(self) -> Tuple[str, Optional[str]]:
        """Waits for the OAuth authorization callback and shuts down the server."""
        if self._server is None:
            await self.start()
        assert self._result_future is not None
        try:
            return await asyncio.wait_for(self._result_future, timeout=self.timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Timed out after {self.timeout:.0f}s waiting for OAuth callback at {self.redirect_uri}."
            ) from exc
        finally:
            await self.stop()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        status_line = "404 Not Found"
        body = "Not Found"
        try:
            request_line_bytes = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not request_line_bytes:
                return
            request_line = request_line_bytes.decode("utf-8", errors="replace").strip()
            parts = request_line.split(" ")
            target = parts[1] if len(parts) >= 2 else "/"

            # Drain HTTP headers
            while True:
                header_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not header_line or header_line in (b"\r\n", b"\n"):
                    break

            parsed = urlsplit(target)
            if parsed.path != self.callback_path:
                await self._write_http_response(writer, status_line, body)
                return

            params = parse_qs(parsed.query, keep_blank_values=False)
            error = params.get("error", [None])[0]
            if error:
                desc = params.get("error_description", [""])[0]
                safe_msg = html.escape(f"{error}: {desc}".strip(": "))
                status_line = "400 Bad Request"
                body = (
                    "<html><body><h2>MCP Authentication Failed</h2>"
                    f"<p>{safe_msg}</p><p>You may close this tab.</p></body></html>"
                )
                await self._write_http_response(writer, status_line, body)
                if self._result_future and not self._result_future.done():
                    self._result_future.set_exception(
                        RuntimeError(f"OAuth authorization rejected: {error} {desc}".strip())
                    )
                return

            code = params.get("code", [None])[0]
            state = params.get("state", [None])[0]
            if not code:
                status_line = "400 Bad Request"
                body = (
                    "<html><body><h2>Invalid OAuth Callback</h2>"
                    "<p>Missing authorization code.</p></body></html>"
                )
                await self._write_http_response(writer, status_line, body)
                if self._result_future and not self._result_future.done():
                    self._result_future.set_exception(
                        RuntimeError("OAuth callback missing required 'code' parameter.")
                    )
                return

            status_line = "200 OK"
            body = (
                "<html><body><h2>Authentication Successful</h2>"
                "<p>Your MCP session is now authorized. You may close this browser tab.</p>"
                "</body></html>"
            )
            await self._write_http_response(writer, status_line, body)
            if self._result_future and not self._result_future.done():
                self._result_future.set_result((code, state))
        except Exception as exc:
            logger.debug("Error handling OAuth loopback callback: %s", exc)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    @staticmethod
    async def _write_http_response(
        writer: asyncio.StreamWriter,
        status_line: str,
        html_body: str,
    ) -> None:
        encoded = html_body.encode("utf-8")
        response = (
            f"HTTP/1.1 {status_line}\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            f"Content-Length: {len(encoded)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("utf-8") + encoded
        writer.write(response)
        await writer.drain()


def create_mcp_oauth_provider(
    server_url: str,
    config: Optional[MCPOAuthConfig] = None,
) -> Any:
    """Builds an mcp.client.auth.OAuthClientProvider with loopback PKCE and token persistence."""
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl

    cfg = config or MCPOAuthConfig()

    # Determine loopback port: honor explicit port, else reuse cached port if free so DCR redirect_uri stays valid.
    preferred_port = cfg.redirect_port
    if preferred_port == 0 and cfg.token_storage == "file":
        probe_storage = FileTokenStorage(server_url=server_url, storage_dir=cfg.storage_dir)
        saved_port = probe_storage.get_saved_redirect_port_sync()
        if saved_port and _is_loopback_port_available(saved_port):
            preferred_port = saved_port

    loopback = LoopbackOAuthServer(
        port=preferred_port,
        callback_path=cfg.callback_path,
        timeout=cfg.timeout,
        host=cfg.redirect_host,
    )

    redirect_uri = AnyUrl(loopback.redirect_uri)
    client_metadata = OAuthClientMetadata(
        client_name=cfg.client_name,
        redirect_uris=[redirect_uri],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        scope=cfg.scopes,
    )

    default_client_info = None
    if cfg.client_id:
        default_client_info = OAuthClientInformationFull(
            client_id=cfg.client_id,
            client_secret=cfg.client_secret,
            redirect_uris=[redirect_uri],
            client_name=cfg.client_name,
            scope=cfg.scopes,
        )

    if cfg.token_storage == "memory":
        storage: Any = InMemoryTokenStorage(client_info=default_client_info)
    else:
        storage = FileTokenStorage(
            server_url=server_url,
            storage_dir=cfg.storage_dir,
            default_client_info=default_client_info,
        )

    async def _default_redirect_handler(auth_url: str) -> None:
        await loopback.start()
        logger.info("MCP OAuth authorization required. Open this URL in your browser: %s", auth_url)
        print(f"\n[MCP OAuth] Authorize access in your browser:\n  {auth_url}\n")
        if cfg.open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception as exc:
                logger.warning("Unable to open browser automatically (%s). Open the URL above manually.", exc)

    redirect_handler = cfg.redirect_handler or _default_redirect_handler
    callback_handler = cfg.callback_handler or loopback.wait_for_callback

    return OAuthClientProvider(
        server_url=server_url,
        client_metadata=client_metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
        timeout=cfg.timeout,
        client_metadata_url=cfg.client_metadata_url,
    )
