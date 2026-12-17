"""HTTP API server — the daemon's single inbound/outbound interface.

Every entry point maps to exactly one talker class — never overridable
from the request body.  The body declares sender (within the talker's
enumerated set); the endpoint declares the talker.

Endpoints:
    POST /api/v1/chat                       — Operator sync (agentctl)
    POST /api/v1/chat/stream                — Operator SSE streaming
    POST /api/v1/inbound/telegram           — Bridge: user inbound (Telegram)
    POST /api/v1/inbound/email              — Bridge: user inbound (email)
    POST /api/v1/inbound/whatsapp           — Bridge: reserved (not yet implemented)
    POST /api/v1/system/event               — System events (automation, bridge delivery errors)
    POST /api/v1/agent/action               — Agent self-actions (reminders, a2a)
    POST /api/v1/tool/invoke                — run_script tool RPC (loopback, capability nonce)
    POST /api/v1/outbound/send              — Literal message to the user's primary bridge, no turn
    GET  /api/v1/status                     — Health check + daemon stats
    GET  /metrics                           — Prometheus metrics exposition
    GET  /api/v1/sessions                   — List active sessions
    GET  /api/v1/cost                       — Cost breakdown by billing period
    GET  /api/v1/monitor                    — Live agentic loop state
    POST /api/v1/sessions/reset             — Reset sessions: "all", a UUID, a talker:sender key or "user"
    GET  /api/v1/sessions/{id}/history      — Session transcript
    POST /api/v1/compact                    — Force diary write + compaction
    POST /api/v1/index                      — Run workspace indexing
    GET  /api/v1/index/status               — Workspace index status
    POST /api/v1/maintain                   — Run memory maintenance
    POST /api/v1/sessions/auto-reset        — Gated weekly user-session reset
    POST /api/v1/keys/probe                 — One small call on every key of every key pool
    GET  /api/v1/plugins                    — Health of every loaded plugin
    GET  /api/v1/plugins/{name}/health      — Health of one plugin

Once the daemon starts shutting down (``HTTPApi.begin_shutdown``), every route
that queues work or starts an operation answers 503: every POST route except
``/tool/invoke``, ``/outbound/send`` and the reserved ``/inbound/whatsapp``.
Reads keep answering.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from typing import (
    TYPE_CHECKING,
    Any,
)  # Any justified: JSON request/response bodies have mixed value types

import httpx
from aiohttp import web

import bridge_client
import metrics
from config import AGENT_SENDERS, OPERATOR_SENDERS, SYSTEM_SENDERS, Talker
from hardening import AT_JOB_SIG_HEADER, at_job_signature
from log_utils import _log_safe
from attachments import Attachment
from plugins import list_plugin_health, plugin_health
from tools import set_dispatching_session, set_dispatching_talker
from tools.indexer import EmbeddingsNotConfigured

if TYPE_CHECKING:
    from metering import MeteringDB
    from lucyd import PriorityMessageQueue
    from session import SessionManager
    from tool_rpc import Capability, CapabilityStore
    from tools import ToolRegistry


log = logging.getLogger(__name__)


class _RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int, cleanup_threshold: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self.cleanup_threshold = cleanup_threshold
        self._hits: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        # Periodic sweep: evict stale keys when dict grows large
        if len(self._hits) > self.cleanup_threshold:
            stale = [
                k for k, v in self._hits.items() if not v or now - v[-1] >= self.window
            ]
            for k in stale:
                del self._hits[k]
        hits = self._hits[key]
        self._hits[key] = [t for t in hits if now - t < self.window]
        if len(self._hits[key]) >= self.max_requests:
            return False
        self._hits[key].append(now)
        return True


class HTTPApi:
    """HTTP API server that feeds messages into the daemon's queue."""

    _AUTH_EXEMPT_PATHS = frozenset(
        {"/api/v1/status", "/metrics", "/api/v1/tool/invoke"}
    )
    # The one route an at-job's body signature authenticates (at-job stability boundary).
    _AT_JOB_PATH = "/api/v1/agent/action"
    _READ_ONLY_PATHS = frozenset(
        {
            "/api/v1/status",
            "/api/v1/sessions",
            "/api/v1/cost",
            "/api/v1/monitor",
            "/api/v1/index/status",
        }
    )

    def __init__(
        self,
        queue: PriorityMessageQueue,
        host: str,
        port: int,
        auth_token: str,
        agent_timeout: float,
        user_name: str,
        get_status: Callable[[], Coroutine[None, None, dict[str, Any]]] | None = None,
        get_sessions: Callable[[], Coroutine[None, None, list[dict[str, Any]]]]
        | None = None,
        get_monitor: Callable[[], dict[str, Any]] | None = None,
        get_history: Callable[[str, bool], Coroutine[None, None, dict[str, Any]]]
        | None = None,
        handle_index_status: Callable[[], Coroutine[None, None, dict[str, Any]]]
        | None = None,
        handle_maintain: Callable[[], Coroutine[None, None, dict[str, Any]]]
        | None = None,
        handle_session_reset: Callable[[], Coroutine[None, None, dict[str, Any]]]
        | None = None,
        handle_key_probe: Callable[[], Coroutine[None, None, dict[str, Any]]]
        | None = None,
        metering_db: MeteringDB | None = None,
        *,
        download_dir: str,
        max_body_bytes: int,
        max_attachment_bytes: int = 0,
        rate_limit: int,
        rate_window: int,
        status_rate_limit: int,
        rate_cleanup_threshold: int,
        handle_index: Callable[
            ..., Coroutine[None, None, dict[str, Any]]
        ],  # Any justified: keyword args vary
        tool_registry: ToolRegistry,
        capability_store: CapabilityStore,
        agent_name: str = "",
        control_queue: asyncio.Queue[dict[str, Any]] | None = None,
        trust_localhost: bool = False,
        bridges_primary: str = "",
        outbound_http_client: httpx.AsyncClient | None = None,
        session_mgr: SessionManager | None = None,
        pipeline_lock_factory: Callable[[str], asyncio.Lock] | None = None,
    ):
        self.queue = queue
        self._control_queue = control_queue or queue
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self._trust_localhost = trust_localhost
        self.agent_timeout = agent_timeout
        self.agent_name = agent_name
        self.user_name = user_name
        self._bridges_primary = bridges_primary
        self._outbound_http_client = outbound_http_client
        self._session_mgr = session_mgr
        self._pipeline_lock_factory = pipeline_lock_factory
        self._tool_registry = tool_registry
        self._capability_store = capability_store
        self._get_status = get_status
        self._get_sessions = get_sessions
        self._get_monitor = get_monitor
        self._get_history = get_history
        self._handle_index_cb = handle_index
        self._handle_index_status_cb = handle_index_status
        self._handle_maintain_cb = handle_maintain
        self._handle_session_reset_cb = handle_session_reset
        self._handle_key_probe_cb = handle_key_probe
        self._metering_db = metering_db
        self._download_dir = download_dir
        self._max_body_bytes = max_body_bytes
        self._max_attachment_bytes = max_attachment_bytes
        self._runner: web.AppRunner | None = None
        self._draining = False
        # Inbound turns that outlasted their HTTP wait (answered 202): each
        # delivery task, with the turn's future it waits on.
        self._late_replies: dict[
            asyncio.Task[None], asyncio.Future[dict[str, Any]]
        ] = {}
        # The operations a handler runs itself, outside the message queue
        # (maintain, the session auto-reset, index): the drain waits for them
        # and /api/v1/status counts them, since the queue's sentinel does not
        # sort behind them (``_operation``).
        self._operations = 0
        self._operations_idle = asyncio.Event()
        self._operations_idle.set()
        self._rate_limiter = _RateLimiter(
            max_requests=rate_limit,
            window_seconds=rate_window,
            cleanup_threshold=rate_cleanup_threshold,
        )
        self._status_rate_limiter = _RateLimiter(
            max_requests=status_rate_limit,
            window_seconds=rate_window,
            cleanup_threshold=rate_cleanup_threshold,
        )

    # ─── Response Helper ─────────────────────────────────────────

    def _json_response(self, data: dict[str, Any], status: int = 200) -> web.Response:
        """Wrap web.json_response with agent identity injection."""
        if self.agent_name:
            data["agent"] = self.agent_name
        resp = web.json_response(data, status=status)
        if self.agent_name:
            resp.headers["X-Lucyd-Agent"] = self.agent_name
        return resp

    def _shutting_down(self) -> web.Response:
        return self._json_response({"error": "shutting down"}, status=503)

    # ─── Lifecycle ────────────────────────────────────────────────

    def begin_shutdown(self) -> None:
        """Refuse new work (503) from now on; the daemon is draining its queue.

        Called by the daemon on its first stop signal, before it queues the
        shutdown sentinel. Every route that queues an item or starts an
        operation checks ``_draining`` with no ``await`` between the check
        and its enqueue, so nothing joins the queue once the sentinel is in.
        Reads stay open, and so do ``/tool/invoke`` (the in-flight turn's
        ``run_script`` calls) and ``/outbound/send`` (delivers without a turn).
        """
        self._draining = True

    @property
    def operations_in_flight(self) -> int:
        """Operations a handler is running outside the message queue."""
        return self._operations

    async def operations_finished(self) -> None:
        """Return once no operation runs outside the message queue."""
        await self._operations_idle.wait()

    @asynccontextmanager
    async def _operation(self) -> AsyncIterator[None]:
        """Count a handler's own work for the drain and the status endpoint.

        Entered right after the handler's ``_draining`` check with no
        ``await`` between them, so an operation either is refused or is
        counted before the daemon's drain looks.
        """
        self._operations += 1
        self._operations_idle.clear()
        try:
            yield
        finally:
            self._operations -= 1
            if not self._operations:
                self._operations_idle.set()

    async def start(self) -> None:
        """Start the HTTP server."""
        app = web.Application(
            middlewares=[self._auth_middleware, self._rate_middleware],
            client_max_size=self._max_body_bytes,
        )
        app.router.add_post("/api/v1/chat", self._handle_chat)
        app.router.add_post("/api/v1/chat/stream", self._handle_chat_stream)
        app.router.add_post("/api/v1/inbound/telegram", self._handle_inbound_telegram)
        app.router.add_post("/api/v1/inbound/email", self._handle_inbound_email)
        app.router.add_post("/api/v1/inbound/whatsapp", self._handle_inbound_whatsapp)
        app.router.add_post("/api/v1/system/event", self._handle_system_event)
        app.router.add_post(self._AT_JOB_PATH, self._handle_agent_action)
        app.router.add_post("/api/v1/tool/invoke", self._handle_tool_invoke)
        app.router.add_post("/api/v1/outbound/send", self._handle_outbound_send)
        app.router.add_get("/api/v1/status", self._handle_status)
        app.router.add_get("/metrics", self._handle_metrics)
        app.router.add_get("/api/v1/sessions", self._handle_sessions)
        app.router.add_get("/api/v1/cost", self._handle_cost)
        app.router.add_get("/api/v1/monitor", self._handle_monitor)
        app.router.add_post("/api/v1/sessions/reset", self._handle_reset)
        app.router.add_get(
            "/api/v1/sessions/{session_id}/history",
            self._handle_history,
        )
        app.router.add_post("/api/v1/compact", self._handle_compact)
        app.router.add_post("/api/v1/index", self._handle_index)
        app.router.add_get("/api/v1/index/status", self._handle_index_status)
        app.router.add_post("/api/v1/maintain", self._handle_maintain)
        app.router.add_post("/api/v1/sessions/auto-reset", self._handle_session_reset)
        app.router.add_post("/api/v1/keys/probe", self._handle_key_probe)
        app.router.add_get("/api/v1/plugins", self._handle_plugins_list)
        app.router.add_get(
            "/api/v1/plugins/{name}/health",
            self._handle_plugin_health,
        )

        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        log.info("HTTP API listening on %s:%d", self.host, self.port)

    async def stop(self) -> None:
        """Graceful shutdown.

        A late reply whose turn has ended is being delivered and is let finish;
        one whose turn never ended (the daemon stops mid-turn) is cancelled.
        """
        for task, future in list(self._late_replies.items()):
            if not future.done():
                task.cancel()
        await asyncio.gather(*self._late_replies, return_exceptions=True)
        if self._runner:
            await self._runner.cleanup()
        # Clean transient download files
        dl_dir = Path(self._download_dir)
        if dl_dir.exists():
            for f in dl_dir.iterdir():
                try:
                    if f.is_file():
                        f.unlink()
                except OSError as e:
                    log.debug("Cleanup: failed to remove %s: %s", f, e)
        log.info("HTTP API stopped")

    # ─── Auth Middleware ──────────────────────────────────────────

    @web.middleware
    async def _auth_middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        # Health check endpoints are always open
        if request.path in self._AUTH_EXEMPT_PATHS:
            r: web.StreamResponse = await handler(request)
            return r

        # Localhost trust is opt-in (e.g., Docker bridge networks where bridges
        # are separate containers).  Default: require bearer token for all requests.
        if self._trust_localhost:
            remote = request.remote or ""
            if remote in ("127.0.0.1", "::1"):
                r = await handler(request)
                return r

        # No token configured = service misconfigured, deny all protected endpoints
        if not self.auth_token:
            return self._json_response(
                {"error": "No auth token configured"},
                status=503,
            )

        # Validate bearer token, or an at-job's body signature on its one route
        auth = request.headers.get("Authorization", "")
        bearer_ok = auth.startswith("Bearer ") and hmac.compare_digest(
            auth[7:], self.auth_token
        )
        if not bearer_ok and not await self._at_job_signature_ok(request):
            log.warning(
                "HTTP API: auth failed from %s %s", request.remote, request.path
            )
            return self._json_response(
                {"error": "unauthorized"},
                status=401,
            )
        resp: web.StreamResponse = await handler(request)
        return resp

    async def _at_job_signature_ok(self, request: web.Request) -> bool:
        """Whether the request is an at-job whose signature matches its exact body.

        Accepted on ``POST /api/v1/agent/action`` only, so a job read out of the
        spool can replay its own body and reach nothing else
        (``hardening.at_job_signature``). aiohttp caches the body, so the handler
        parses the same bytes verified here.
        """
        signature = request.headers.get(AT_JOB_SIG_HEADER)
        # compare_digest refuses a non-ASCII str; a hex digest is ASCII.
        if (
            signature is None
            or not signature.isascii()
            or request.method != "POST"
            or request.path != self._AT_JOB_PATH
        ):
            return False
        expected = at_job_signature(self.auth_token, await request.read())
        return hmac.compare_digest(signature, expected)

    # ─── Rate Limit Middleware ────────────────────────────────────

    @web.middleware
    async def _rate_middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        # run_script scripts may legitimately burst many tool calls; the path is
        # loopback + capability gated, so the per-IP message limiter doesn't apply.
        if request.path == "/api/v1/tool/invoke":
            return await handler(request)
        client_ip = request.remote or "unknown"
        if request.path in self._READ_ONLY_PATHS or (
            request.path.startswith("/api/v1/sessions/") and request.method == "GET"
        ):
            limiter = self._status_rate_limiter
        else:
            limiter = self._rate_limiter
        if not limiter.check(client_ip):
            return self._json_response(
                {"error": "rate limit exceeded"},
                status=429,
            )
        resp: web.StreamResponse = await handler(request)
        return resp

    # ─── Attachment Decoding ─────────────────────────────────────

    def _extract_attachments(self, body: dict[str, Any]) -> list[Attachment] | None:
        """Extract and decode attachments from an HTTP request body."""
        raw = body.get("attachments")
        if raw and isinstance(raw, list):
            return self._decode_attachments(raw) or None
        return None

    def _decode_attachments(self, raw: list[dict[str, Any]]) -> list[Attachment]:
        """Decode base64 attachments from HTTP body, save to disk.

        Each item must have 'content_type' and 'data' (base64-encoded).
        Optional 'filename' for the original name.
        Returns list of Attachment objects with local paths.
        Raises web.HTTPBadRequest on malformed base64.
        Skips attachments exceeding max_attachment_bytes.
        """
        dl_dir = Path(self._download_dir)
        dl_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

        attachments = []
        for item in raw:
            content_type = item.get("content_type", "")
            data_b64 = item.get("data", "")
            if not content_type or not data_b64:
                continue

            try:
                data = base64.b64decode(data_b64)
            except (
                ValueError,
                TypeError,
            ):  # binascii.Error is a ValueError; TypeError for non-str input
                raise web.HTTPBadRequest(
                    text='{"error": "invalid base64 in attachment"}',
                    content_type="application/json",
                ) from None  # noqa: B904 — intentional: hide decode internals from client

            if self._max_attachment_bytes and len(data) > self._max_attachment_bytes:
                log.warning(
                    "HTTP attachment rejected: %d bytes > limit %d",
                    len(data),
                    self._max_attachment_bytes,
                )
                continue

            filename = item.get("filename", "attachment")
            ts = int(time.time() * 1000)
            safe_name = f"{ts}_{Path(filename).name}"
            local_path = dl_dir / safe_name
            local_path.write_bytes(data)

            attachments.append(
                Attachment(
                    content_type=content_type,
                    local_path=str(local_path),
                    filename=Path(filename).name,
                    size=len(data),
                    is_voice=bool(item.get("is_voice", False)),
                )
            )
            log.debug("HTTP attachment saved: %s (%d bytes)", local_path, len(data))

        return attachments

    # ─── Outbound Attachment Encoding ────────────────────────────

    _CONTENT_TYPE_MAP: dict[str, str] = {
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".m4a": "audio/mp4",
        ".wav": "audio/wav",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".pdf": "application/pdf",
    }

    @classmethod
    def _encode_outbound_attachments(
        cls,
        result: dict[str, Any],
    ) -> None:
        """Replace file-path attachments with base64-encoded dicts (in-place).

        Outbound attachments are produced by tools (e.g. TTS) and stored as
        local file paths. Channel bridges run in separate containers and
        cannot access the daemon's filesystem, so we encode file content
        into the HTTP response — symmetric with how inbound attachments
        are base64-encoded by the bridge.
        """
        paths: list[str] = result.get("attachments") or []
        if not paths:
            return

        encoded: list[dict[str, str]] = []
        for path_str in paths:
            p = Path(path_str)
            if not p.exists():
                log.warning("Outbound attachment not found, skipping: %s", path_str)
                continue
            ct = cls._CONTENT_TYPE_MAP.get(p.suffix.lower(), "application/octet-stream")
            data = p.read_bytes()
            encoded.append(
                {
                    "filename": p.name,
                    "content_type": ct,
                    "data": base64.b64encode(data).decode(),
                }
            )
            log.debug("Encoded outbound attachment: %s (%d bytes)", p.name, len(data))

        result["attachments"] = encoded

    # ─── Envelope Helpers ─────────────────────────────────────────

    async def _parse_body(self, request: web.Request) -> dict[str, Any] | web.Response:
        """Parse JSON body or return a 400 response."""
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except (json.JSONDecodeError, ValueError):
            return self._json_response({"error": "invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return self._json_response(
                {"error": "JSON body must be an object"}, status=400
            )
        return body

    def _text_field(
        self,
        body: dict[str, Any],
        field: str,
    ) -> str | web.Response:
        """Read a field the handler treats as text, or return a 400 naming it.

        JSON carries any type where a handler expects a message; ``.strip()``
        on a number is an ``AttributeError`` the caller would see as a 500.
        An absent field is the empty string — the handlers that need one
        decide that themselves, because most accept attachments instead.
        """
        if field not in body:
            return ""
        value = body[field]
        if not isinstance(value, str):
            return self._json_response(
                {"error": f'"{field}" must be a string, got {type(value).__name__}'},
                status=400,
            )
        return value.strip()

    def _validate_sender(
        self,
        sender: str,
        allowed: frozenset[str],
        talker: Talker,
    ) -> web.Response | None:
        """Reject requests whose sender isn't in the talker's allowed set."""
        if sender not in allowed:
            return self._json_response(
                {
                    "error": f"invalid sender for talker={talker!r}: {sender!r}",
                    "allowed": sorted(allowed),
                },
                status=400,
            )
        return None

    # ─── Endpoints ────────────────────────────────────────────────

    async def _handle_chat(self, request: web.Request) -> web.Response:
        """POST /api/v1/chat — operator sync message + response."""
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body

        message = self._text_field(body, "message")
        if isinstance(message, web.Response):
            return message
        attachments = self._extract_attachments(body)
        if not message and not attachments:
            return self._json_response(
                {"error": '"message" field is required'},
                status=400,
            )

        sender = str(body.get("sender", "agentctl"))
        err = self._validate_sender(sender, OPERATOR_SENDERS, "operator")
        if err is not None:
            return err

        context = str(body.get("context", ""))
        text = f"[{context}] {message}" if context else message

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        queue_item: dict[str, Any] = {
            "talker": "operator",
            "sender": sender,
            "text": text,
            "response_future": future,
        }
        if attachments:
            queue_item["attachments"] = attachments

        if self._draining:
            return self._shutting_down()
        await self.queue.put(queue_item)
        log.info(
            "HTTP /chat queued: operator:%s attachments=%d",
            _log_safe(sender),
            len(attachments) if attachments else 0,
        )

        try:
            result = await asyncio.wait_for(future, timeout=self.agent_timeout)
            self._encode_outbound_attachments(result)
            return self._json_response(result, status=200)
        except TimeoutError:
            log.error("HTTP /chat timeout for operator:%s", _log_safe(sender))
            return self._json_response({"error": "processing timeout"}, status=408)

    async def _handle_chat_stream(self, request: web.Request) -> web.StreamResponse:
        """POST /api/v1/chat/stream — operator SSE streaming."""
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body

        message = self._text_field(body, "message")
        if isinstance(message, web.Response):
            return message
        attachments = self._extract_attachments(body)
        if not message and not attachments:
            return self._json_response(
                {"error": '"message" field is required'}, status=400
            )

        sender = str(body.get("sender", "agentctl"))
        err = self._validate_sender(sender, OPERATOR_SENDERS, "operator")
        if err is not None:
            return err

        context = str(body.get("context", ""))
        text = f"[{context}] {message}" if context else message

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        # The turn's events (status lines, the reply, done), sent as SSE
        delta_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        queue_item: dict[str, Any] = {
            "talker": "operator",
            "sender": sender,
            "text": text,
            "response_future": future,
            "stream_queue": delta_queue,
        }
        if attachments:
            queue_item["attachments"] = attachments

        # Queued before the SSE response opens, so a refusal is a plain 503.
        if self._draining:
            return self._shutting_down()
        await self.queue.put(queue_item)

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        got_done = False
        try:
            # Send the turn's events as SSE until done
            while True:
                try:
                    event = await asyncio.wait_for(
                        delta_queue.get(), timeout=self.agent_timeout
                    )
                except TimeoutError:
                    await resp.write(b'event: error\ndata: {"error": "timeout"}\n\n')
                    got_done = True
                    break
                if event is None:
                    break  # sentinel
                # Route error events to SSE error channel
                if event.get("error"):
                    event_data = json.dumps(event, ensure_ascii=False)
                    await resp.write(f"event: error\ndata: {event_data}\n\n".encode())
                    got_done = True
                    break
                event_data = json.dumps(event, ensure_ascii=False)
                await resp.write(f"data: {event_data}\n\n".encode())
                if event.get("done"):
                    got_done = True
                    break
            # Guarantee a terminal event — covers sentinel-only (no events)
            if not got_done:
                await resp.write(b'data: {"done": true, "stop_reason": "end_turn"}\n\n')
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            try:
                await resp.write_eof()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass  # client already disconnected

        return resp

    async def _handle_inbound_telegram(
        self, request: web.Request
    ) -> web.StreamResponse:
        """POST /api/v1/inbound/telegram — Telegram bridge forwards user message."""
        return await self._handle_user_inbound(request, channel="telegram")

    async def _handle_inbound_email(self, request: web.Request) -> web.StreamResponse:
        """POST /api/v1/inbound/email — Email bridge forwards user message."""
        return await self._handle_user_inbound(request, channel="email")

    async def _handle_inbound_whatsapp(self, request: web.Request) -> web.Response:
        """POST /api/v1/inbound/whatsapp — reserved (no bridge yet)."""
        return self._json_response(
            {"error": "whatsapp bridge not implemented"}, status=501
        )

    async def _handle_user_inbound(
        self, request: web.Request, channel: str
    ) -> web.StreamResponse:
        """Shared bridge handler — talker=user, sender auto-injected.

        A turn still running after ``agent_timeout`` is answered 202 and its
        reply goes out through the proactive bridge ``/send`` path when it ends
        (``_deliver_late_reply``). When the bridge has disconnected by the time
        the daemon writes the reply, the same path delivers it. A caller that
        passes a message on for the user and does not deliver the reply itself
        sends ``"deliver": "bridge"``: answered 202 at once, the reply takes the
        same path, so the turn's own row is its one record (a caller that
        resent it through ``/outbound/send`` stored it twice).
        """
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body

        message = self._text_field(body, "message")
        if isinstance(message, web.Response):
            return message
        attachments = self._extract_attachments(body)
        if not message and not attachments:
            return self._json_response(
                {"error": '"message" field is required'},
                status=400,
            )
        deliver = body.get("deliver")
        if deliver is not None and deliver != "bridge":
            return self._json_response(
                {"error": '"deliver" takes only "bridge" (or is left out)'},
                status=400,
            )

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        queue_item: dict[str, Any] = {
            "talker": "user",
            "sender": self.user_name,
            "channel": channel,
            "text": message,
            "response_future": future,
        }
        if attachments:
            queue_item["attachments"] = attachments

        if self._draining:
            return self._shutting_down()
        await self.queue.put(queue_item)
        log.info(
            "HTTP /inbound/%s queued: user:%s attachments=%d",
            channel,
            _log_safe(self.user_name),
            len(attachments) if attachments else 0,
        )

        if deliver == "bridge":
            log.info(
                "HTTP /inbound/%s: deliver=bridge; the reply follows through the bridge",
                channel,
            )
            return self._reply_through_bridge(channel, future)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(future), timeout=self.agent_timeout
            )
        except TimeoutError:
            # The turn runs on (agent_timeout bounds one provider call, a turn
            # makes many): its reply goes out through the bridge's /send when it
            # ends, and 202 tells the bridge so (no notice, nothing to deliver).
            log.warning(
                "HTTP /inbound/%s: no reply within %.0fs; the turn runs on, "
                "its reply follows through the bridge",
                channel,
                self.agent_timeout,
            )
            return self._reply_through_bridge(channel, future)

        # Capture original on-disk attachment paths before encoding for HTTP —
        # the bridge fallback re-reads from disk and uses ``data_b64``,
        # while ``_encode_outbound_attachments`` mutates the result in place
        # and produces the HTTP-side ``data`` shape.
        reply_attachment_paths: list[str] = list(result.get("attachments") or [])
        self._encode_outbound_attachments(result)

        return await self._write_inbound_response(
            request,
            channel,
            result,
            reply_attachment_paths,
        )

    def _reply_through_bridge(
        self,
        channel: str,
        future: asyncio.Future[dict[str, Any]],
    ) -> web.Response:
        """Answer 202: the turn's reply goes out through the bridge's /send when it ends."""
        task = asyncio.create_task(self._deliver_late_reply(channel, future))
        self._late_replies[task] = future
        task.add_done_callback(self._late_replies.pop)
        return self._json_response(
            {"accepted": True, "reply_follows": True}, status=202
        )

    async def _deliver_late_reply(
        self,
        channel: str,
        future: asyncio.Future[dict[str, Any]],
    ) -> None:
        """Send an inbound turn's reply through the bridge once the turn ends (its caller got 202)."""
        result = await future
        await self._fallback_to_bridge(
            channel, result, list(result.get("attachments") or [])
        )

    async def _write_inbound_response(
        self,
        request: web.Request,
        channel: str,
        result: dict[str, Any],
        reply_attachment_paths: list[str],
    ) -> web.StreamResponse:
        """Write the inbound JSON reply, falling back to the bridge on disconnect.

        Uses StreamResponse so we observe write failures from the handler
        (a plain ``web.Response`` is written by aiohttp after the handler
        returns, hiding the failure). On connection-closed during write,
        if the result carries deliverable user content, push it via the
        bridge's proactive ``/send`` path.
        """
        if self.agent_name:
            result["agent"] = self.agent_name
        body_bytes = json.dumps(result).encode("utf-8")
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
        if self.agent_name:
            resp.headers["X-Lucyd-Agent"] = self.agent_name
        resp.content_length = len(body_bytes)

        try:
            await resp.prepare(request)
            await resp.write(body_bytes)
            await resp.write_eof()
            return resp
        except (
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            asyncio.CancelledError,
        ) as e:
            log.warning(
                "HTTP /inbound/%s reply write failed (%s: %s); attempting bridge fallback",
                channel,
                type(e).__name__,
                e,
            )
            await self._fallback_to_bridge(channel, result, reply_attachment_paths)
            return resp

    async def _fallback_to_bridge(
        self,
        channel: str,
        result: dict[str, Any],
        reply_attachment_paths: list[str],
    ) -> None:
        """Deliver an inbound reply via the bridge's proactive /send path.

        Used when the bridge that originated the inbound request has
        already disconnected by the time the daemon's reply lands, and
        for the reply of a turn its caller got 202 for. Sends what a
        bridge sends on the 200 path: the ``reply`` text and attachments,
        a failed user turn's ``[behavior] error_message`` included;
        nothing for a silenced reply or a result without either. An
        attachment it cannot read is logged and left out.
        """
        if result.get("silent"):
            return
        text = (result.get("reply") or "").strip()
        if not text and not reply_attachment_paths:
            return

        if not self._bridges_primary:
            log.warning(
                "/inbound/%s fallback skipped: no primary bridge configured", channel
            )
            return
        if self._outbound_http_client is None:
            log.warning(
                "/inbound/%s fallback skipped: no outbound http client", channel
            )
            return

        outbound: list[bridge_client.OutboundAttachment] = []
        for path_str in reply_attachment_paths:
            p = Path(path_str)
            try:
                data = p.read_bytes()
            except FileNotFoundError:
                log.warning(
                    "/inbound/%s fallback: attachment missing on disk: %s",
                    channel,
                    path_str,
                )
                continue
            except OSError as e:
                log.error(
                    "/inbound/%s fallback: cannot read attachment %s, sending without it: %s",
                    channel,
                    path_str,
                    e,
                )
                continue
            ct = self._CONTENT_TYPE_MAP.get(
                p.suffix.lower(), "application/octet-stream"
            )
            outbound.append(
                {
                    "filename": p.name,
                    "content_type": ct,
                    "data_b64": base64.b64encode(data).decode("ascii"),
                }
            )

        if not text and not outbound:
            return

        try:
            await bridge_client.send_to_user(
                text=text,
                attachments=outbound,
                primary=self._bridges_primary,
                token=self.auth_token,
                http_client=self._outbound_http_client,
            )
            log.info(
                "/inbound/%s reply delivered via bridge fallback (text=%d chars, attachments=%d%s)",
                channel,
                len(text),
                len(outbound),
                ", a failed turn's error_message" if result.get("error") else "",
            )
        except bridge_client.BridgeDeliveryError as e:
            log.error("/inbound/%s bridge fallback delivery failed: %s", channel, e)

    async def _handle_system_event(self, request: web.Request) -> web.Response:
        """POST /api/v1/system/event — external events (cron, webhooks, errors)."""
        return await self._queue_ephemeral(request, "system", SYSTEM_SENDERS)

    async def _handle_agent_action(self, request: web.Request) -> web.Response:
        """POST /api/v1/agent/action — agent self-actions (reminders, a2a)."""
        return await self._queue_ephemeral(request, "agent", AGENT_SENDERS)

    async def _handle_tool_invoke(self, request: web.Request) -> web.Response:
        """POST /api/v1/tool/invoke — capability-scoped tool dispatch for run_script.

        Loopback-only, authenticated by a per-run capability nonce (X-Tool-Cap),
        NOT the bearer token. Dispatches a single tool through the same registry
        the agentic loop uses. Inert unless a run_script call has minted a
        capability. Body: {"name": str, "arguments": object}.
        """
        if (request.remote or "") not in ("127.0.0.1", "::1"):
            log.warning("tool/invoke rejected non-loopback caller: %s", request.remote)
            return self._json_response({"error": "forbidden"}, status=403)
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body
        name = body.get("name", "")
        arguments = body.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return self._json_response(
                {"error": '"name" (string) and "arguments" (object) required'},
                status=400,
            )
        nonce = request.headers.get("X-Tool-Cap", "")
        cap = self._capability_store.check(nonce, name)
        if cap is None:
            return self._json_response(
                {"error": "invalid capability or tool not allowed"},
                status=403,
            )
        result = await asyncio.create_task(self._invoke_as(cap, name, arguments))
        self._capability_store.record(nonce, name, arguments, result["text"])
        return self._json_response(
            {"text": result["text"], "attachments": result.get("attachments", [])},
        )

    async def _invoke_as(
        self,
        cap: Capability,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Run tool *name* as the turn that minted *cap*.

        Called in a task of its own, so the session and talker it sets end
        with the call and never reach the connection's next request.
        """
        set_dispatching_session(cap.session_id)
        set_dispatching_talker(cap.talker)
        return await self._tool_registry.execute(name, arguments)

    async def _handle_outbound_send(self, request: web.Request) -> web.Response:
        """POST /api/v1/outbound/send — literal delivery, no agent turn.

        Delivers a literal message to the user via the configured primary
        bridge, for external automation and for an at-job an older build
        spooled against this route (no current tool schedules one). Body:
        ``{"text": str, "attachments": [...]?}``.
        """
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body
        text = self._text_field(body, "text")
        if isinstance(text, web.Response):
            return text
        attachments = body.get("attachments", [])
        if not isinstance(attachments, list):
            return self._json_response(
                {
                    "error": '"attachments" must be a list of '
                    "{filename, content_type, data_b64} items, got "
                    f"{type(attachments).__name__}"
                },
                status=400,
            )
        if not text and not attachments:
            return self._json_response(
                {"error": '"text" or "attachments" required'},
                status=400,
            )

        if not self._bridges_primary:
            return self._json_response(
                {"error": "no primary bridge configured"},
                status=503,
            )
        if self._outbound_http_client is None:
            return self._json_response(
                {"error": "outbound http client not configured"},
                status=503,
            )

        try:
            await bridge_client.send_to_user(
                text=text,
                attachments=attachments,
                primary=self._bridges_primary,
                token=self.auth_token,
                http_client=self._outbound_http_client,
            )
        except bridge_client.BridgeDeliveryError as e:
            log.warning("Outbound send failed: %s", e)
            return self._json_response({"error": str(e)}, status=502)

        # Append the outbound to the user's session so a follow-up reply
        # has the message in history. Mirrors send_message tool behavior;
        # without this, a message delivered here disappears from the agent's
        # context as soon as compaction runs.
        if self._session_mgr and self._pipeline_lock_factory and self.user_name:
            target_key = f"user:{self.user_name}"
            attachment_refs: list[dict[str, Any]] = [
                {
                    "filename": a.get("filename", "attachment"),
                    "content_type": a.get("content_type", "application/octet-stream"),
                }
                for a in attachments
            ]
            meta = {
                "from": "outbound_endpoint",
                "fired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            try:
                async with self._pipeline_lock_factory(target_key):
                    await self._session_mgr.append_outbound_to_user(
                        target_key=target_key,
                        text=text,
                        attachment_refs=attachment_refs,
                        source_metadata=meta,
                    )
            except Exception as e:
                log.warning(
                    "Outbound delivered but session append failed: %s",
                    e,
                )

        return self._json_response({"delivered": True}, status=200)

    async def _queue_ephemeral(
        self,
        request: web.Request,
        talker: Talker,
        allowed: frozenset[str],
    ) -> web.Response:
        """Shared handler for fire-and-forget system/agent events."""
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body

        message = self._text_field(body, "message")
        if isinstance(message, web.Response):
            return message
        attachments = self._extract_attachments(body)
        if not message and not attachments:
            return self._json_response(
                {"error": '"message" field is required'},
                status=400,
            )

        sender = str(body.get("sender", ""))
        err = self._validate_sender(sender, allowed, talker)
        if err is not None:
            return err

        queue_item: dict[str, Any] = {
            "talker": talker,
            "sender": sender,
            "text": message,
        }
        if attachments:
            queue_item["attachments"] = attachments
        if self._draining:
            return self._shutting_down()
        await self.queue.put(queue_item)

        log.info(
            "HTTP queued: %s:%s attachments=%d",
            talker,
            _log_safe(sender),
            len(attachments) if attachments else 0,
        )

        return self._json_response(
            {
                "accepted": True,
                "queued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            status=202,
        )

    async def _handle_metrics(self, request: web.Request) -> web.Response:
        """GET /metrics — Prometheus text format."""
        # Update gauges that are only refreshed on scrape
        if self._get_status:
            await self._get_status()  # triggers gauge updates in _build_status
        body = metrics.generate_latest()
        return web.Response(body=body, content_type="text/plain", charset="utf-8")

    async def _handle_status(self, request: web.Request) -> web.Response:
        """GET /api/v1/status — health check + stats."""
        status = (await self._get_status()) if self._get_status else {"status": "ok"}

        return self._json_response(status, status=200)

    async def _handle_sessions(self, request: web.Request) -> web.Response:
        """GET /api/v1/sessions — list active sessions."""
        sessions = (await self._get_sessions()) if self._get_sessions else []

        return self._json_response({"sessions": sessions}, status=200)

    async def _handle_cost(self, request: web.Request) -> web.Response:
        """GET /api/v1/cost — raw cost records for a billing period (YYYY-MM)."""
        period = request.query.get("period", time.strftime("%Y-%m"))
        if not self._metering_db:
            return self._json_response({"error": "metering not available"}, status=400)
        return self._json_response(await self._metering_db.get_records(period))

    async def _handle_monitor(self, request: web.Request) -> web.Response:
        """GET /api/v1/monitor — live agentic loop state."""
        monitor_data = (
            self._get_monitor() if self._get_monitor else {"state": "unknown"}
        )

        return self._json_response(monitor_data, status=200)

    async def _handle_plugins_list(self, request: web.Request) -> web.Response:
        """GET /api/v1/plugins — list loaded plugins with their configured state."""
        return self._json_response({"plugins": list_plugin_health()}, status=200)

    async def _handle_plugin_health(self, request: web.Request) -> web.Response:
        """GET /api/v1/plugins/{name}/health — health for a single plugin."""
        name = request.match_info["name"]
        health = plugin_health(name)
        if health is None:
            return self._json_response(
                {"error": f"plugin {name!r} not loaded"},
                status=404,
            )
        return self._json_response(health, status=200)

    async def _handle_reset(self, request: web.Request) -> web.Response:
        """POST /api/v1/sessions/reset — reset sessions.

        Routes the reset through the message queue so it serializes
        with message processing (no race with _process_message).
        """
        body = await self._parse_body(request)
        if isinstance(body, web.Response):
            return body

        # Required, with no default: an omitted target used to mean "all", so a
        # caller who left the field out closed every open session.
        raw_target = body.get("target")
        if not isinstance(raw_target, str) or not raw_target.strip():
            return self._json_response(
                {
                    "error": '"target" is required and must be a non-empty string: '
                    '"all" to close every session, a session UUID, a session '
                    'key such as "system:automation", or "user" for the user '
                    "session"
                },
                status=400,
            )
        target = raw_target.strip()

        # Route through control queue (priority over messages)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        reset_msg: dict[str, Any] = {
            "type": "reset",
            "sender": target,
            "response_future": future,
        }
        if target == "all":
            reset_msg["all"] = True
        if self._draining:
            return self._shutting_down()
        await self._control_queue.put(reset_msg)

        try:
            result = await asyncio.wait_for(future, timeout=self.agent_timeout)
        except TimeoutError:
            return self._json_response(
                {"error": "reset timed out"},
                status=408,
            )

        return self._json_response(result, status=200)

    async def _handle_history(self, request: web.Request) -> web.Response:
        """GET /api/v1/sessions/{session_id}/history — session transcript."""
        session_id = request.match_info["session_id"]
        full = request.query.get("full", "").lower() in ("true", "1", "yes")

        if self._get_history:
            history_data = await self._get_history(session_id, full)
        else:
            history_data = {"session_id": session_id, "events": []}

        return self._json_response(history_data, status=200)

    async def _handle_compact(self, request: web.Request) -> web.Response:
        """POST /api/v1/compact — force diary write + compaction.

        Routes through the message queue to serialize with message processing.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        if self._draining:
            return self._shutting_down()
        await self.queue.put(
            {
                "type": "compact",
                "response_future": future,
            }
        )

        try:
            result = await asyncio.wait_for(future, timeout=self.agent_timeout)
        except TimeoutError:
            return self._json_response(
                {"error": "compact timed out"},
                status=408,
            )

        # A failed night — no diary, no MEMORY.md upkeep, no compaction — is an
        # error status, not a 2xx: the cron job's `curl -f` and any other
        # exit-code check must see it fail. The body is the result either way.
        status = 200 if result.get("status") == "completed" else 500
        return self._json_response(result, status=status)

    async def _handle_index(self, request: web.Request) -> web.Response:
        """POST /api/v1/index — run workspace indexing."""
        full = False
        if request.body_exists:
            body = await self._parse_body(request)
            if isinstance(body, web.Response):
                return body
            raw_full = body.get("full", False)
            # No truthiness: bool("false") is True, and a full run re-embeds
            # every workspace file at the embedding provider's price.
            if not isinstance(raw_full, bool):
                return self._json_response(
                    {
                        "error": '"full" must be a boolean (true or false), got '
                        f"{type(raw_full).__name__}; a full run re-embeds "
                        "every workspace file and is billed, so a value "
                        "that merely looks like one is not accepted"
                    },
                    status=400,
                )
            full = raw_full

        if self._draining:
            return self._shutting_down()
        try:
            async with self._operation():
                result = await self._handle_index_cb(full=full)
        except EmbeddingsNotConfigured as e:
            # A deployment without embeddings, not a fault: the container
            # indexes hourly, so this must not log a traceback every hour.
            log.warning("Index endpoint: %s", e)
            return self._json_response({"error": str(e)}, status=503)
        except Exception:
            log.exception("Index endpoint failed")
            return self._json_response(
                {"error": "internal error"},
                status=500,
            )

        return self._json_response(result, status=200)

    async def _handle_index_status(self, request: web.Request) -> web.Response:
        """GET /api/v1/index/status — workspace index status."""
        if not self._handle_index_status_cb:
            return self._json_response(
                {"error": "index status not available"},
                status=503,
            )

        try:
            result = await self._handle_index_status_cb()
        except Exception:
            log.exception("Index status endpoint failed")
            return self._json_response(
                {"error": "internal error"},
                status=500,
            )

        return self._json_response(result, status=200)

    async def _handle_maintain(self, request: web.Request) -> web.Response:
        """POST /api/v1/maintain — run memory maintenance."""
        if not self._handle_maintain_cb:
            return self._json_response(
                {"error": "maintenance not available"},
                status=503,
            )

        if self._draining:
            return self._shutting_down()
        try:
            async with self._operation():
                result = await self._handle_maintain_cb()
        except Exception:
            log.exception("Maintain endpoint failed")
            return self._json_response(
                {"error": "internal error"},
                status=500,
            )

        return self._json_response(result, status=200)

    async def _handle_key_probe(self, request: web.Request) -> web.Response:
        """POST /api/v1/keys/probe — one small call on every key of every key pool."""
        if not self._handle_key_probe_cb:
            return self._json_response({"error": "key probe not available"}, status=503)
        if self._draining:
            return self._shutting_down()
        try:
            async with self._operation():
                result = await self._handle_key_probe_cb()
        except Exception:
            log.exception("Key probe endpoint failed")
            return self._json_response({"error": "internal error"}, status=500)
        return self._json_response(result, status=200)

    async def _handle_session_reset(self, request: web.Request) -> web.Response:
        """POST /api/v1/sessions/auto-reset — gated weekly user-session reset."""
        if not self._handle_session_reset_cb:
            return self._json_response(
                {"error": "session auto-reset not available"},
                status=503,
            )

        if self._draining:
            return self._shutting_down()
        try:
            async with self._operation():
                result = await self._handle_session_reset_cb()
        except Exception:
            log.exception("Session auto-reset endpoint failed")
            return self._json_response(
                {"error": "internal error"},
                status=500,
            )

        return self._json_response(result, status=200)
