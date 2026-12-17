"""Web tools — web_search and web_fetch.

web_search: Search via external API (Brave Search by default). Each request
the provider answers is metered at ``[tools.web_search.cost]``, billed to the
dispatching session.
web_fetch: Fetch URL and convert HTML to readable text; a PDF comes back as
the text pdf_read's reader extracts from it.
"""

from __future__ import annotations

import gzip
import http.client
import ipaddress
import json
import logging
import re
import socket
import string
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
)  # Any justified: urllib handler returns http.client.HTTPResponse (untyped)

import idna

from . import ToolSpec, dispatching_session, wrap_untrusted
from .pdf import ReaderCrashed, read_pdf

from async_utils import run_blocking
from providers import Usage

log = logging.getLogger(__name__)

# Set at startup
_search_api_key: str = ""
_search_provider: str = "brave"
_search_api_url: str = ""
_search_timeout: int = 15
_fetch_timeout: int = 15
_search_cost_per_1k_requests: float = 0.0
_search_cost_currency: str = "USD"
_metering: MeteringDB | None = None
_converter: CurrencyConverter | None = None

# Default API URLs per provider (used when api_url is not configured)
_PROVIDER_URLS: dict[str, str] = {
    "brave": "https://api.search.brave.com/res/v1/web/search",
}

# [tools.web_search.cost] per_1k_requests prices a block of this many requests.
_PRICED_REQUESTS = 1000

# A search API has no model: the metering row names what was bought, one web
# search request, in its model and its call_type column.
_METERED_AS = "web_search"


if TYPE_CHECKING:
    from config import Config
    from conversion import CurrencyConverter
    from metering import MeteringDB


def configure(
    config: Config,
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
    **_: object,
) -> None:
    global \
        _search_api_key, \
        _search_provider, \
        _search_api_url, \
        _search_timeout, \
        _fetch_timeout
    global _search_cost_per_1k_requests, _search_cost_currency, _metering, _converter
    _metering = metering
    _converter = converter
    _search_api_key = config.web_search_api_key
    _search_provider = config.web_search_provider
    _search_api_url = config.web_search_api_url
    _search_timeout = config.web_search_timeout
    _fetch_timeout = config.web_fetch_timeout
    _search_cost_per_1k_requests = config.web_search_cost_per_1k_requests
    _search_cost_currency = config.web_search_cost_currency
    search_url = _search_api_url or _PROVIDER_URLS.get(_search_provider, "")
    cleartext_host = _cleartext_host(search_url) if _search_api_key else ""
    if cleartext_host:
        log.warning(
            "Web search: api_url %s is cleartext http:// to %s, which is not a "
            "loopback host: the API key and every query cross the network "
            "unencrypted. Acceptable when %s is reachable only on a private "
            "network; otherwise use an https:// api_url.",
            search_url,
            cleartext_host,
            cleartext_host,
        )


def _cleartext_host(url: str) -> str:
    """The host *url* sends the search key to unencrypted; "" if none.

    "" for https and for a loopback host: ``localhost`` itself, or an IP
    literal in 127.0.0.0/8 or ::1. Any other name counts as remote, whatever
    it starts with (the voice plugins hold the same rule as their own copies).
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "http" or host == "localhost":
        return ""
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name, not an IP literal
        return host
    return "" if is_loopback else host


# ─── SSRF Protection ────────────────────────────────────────────

_ALLOWED_SCHEMES = {"http", "https"}

# What a request line or a Host header cannot carry as it is: a space, a
# control character, anything past ASCII.
_UNSENDABLE = re.compile(r"[^\x21-\x7e]")


def _wire_url(url: str) -> str:
    """The URL as a browser sends it: a request line and a Host header are ASCII.

    The host goes out in its IDNA form, IDNA 2008 with the UTS 46 mapping, as
    browsers send it (Python's "idna" codec is IDNA 2003, which turns ß into ss:
    another domain); the user info, path, query and fragment have their spaces,
    control characters and non-ASCII characters percent-encoded as UTF-8, every
    other character and escape kept. A URL with none of them comes back as it is.
    Raises ValueError: a netloc urlsplit refuses, a host with no IDNA form
    (idna.IDNAError).
    """
    if not _UNSENDABLE.search(url):
        return url
    parts = urllib.parse.urlsplit(url)
    userinfo, at, hostport = parts.netloc.rpartition("@")
    host, colon, port = hostport.partition(":")
    if not host.isascii():  # an IPv6 literal ("[" up to its first ":") is ASCII
        host = idna.encode(host, uts46=True).decode("ascii")

    def _quote(part: str) -> str:
        return urllib.parse.quote(part, safe=string.punctuation)

    netloc = f"{_quote(userinfo)}{at}{host}{colon}{port}"
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            netloc,
            _quote(parts.path),
            _quote(parts.query),
            _quote(parts.fragment),
        )
    )


def _is_private_ip(addr: str) -> bool:
    """Check if an IP address is private/loopback/reserved.

    Handles non-standard encodings (octal, hex, decimal) that
    ipaddress rejects but socket.inet_aton accepts.
    """
    try:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            # Normalize octal/hex/decimal encodings via inet_aton
            normalized = socket.inet_ntoa(socket.inet_aton(addr))
            ip = ipaddress.ip_address(normalized)
        return ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local
    except (ValueError, OSError):
        return True  # Fail closed: unknown format = block


def _validate_url(url: str) -> tuple[str | None, str | None]:
    """Validate URL for SSRF safety.

    Returns (error_message, resolved_ip).
    error_message is None on success; resolved_ip is None on failure.
    The resolved IP is used by the opener to prevent DNS rebinding.
    """
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return f"Invalid URL: {url}", None

    if parsed.scheme not in _ALLOWED_SCHEMES:
        return f"Blocked URL scheme: {parsed.scheme!r} (only http/https allowed)", None

    hostname = parsed.hostname or ""
    if not hostname:
        return "URL has no hostname", None

    try:
        addrinfos = socket.getaddrinfo(
            hostname, parsed.port or 443, proto=socket.IPPROTO_TCP
        )
    except socket.gaierror:
        return f"Cannot resolve hostname: {hostname}", None

    resolved_ip = None
    for _family, _type, _proto, _canonname, sockaddr in addrinfos:
        ip_str = sockaddr[0]
        if _is_private_ip(str(ip_str)):
            return (
                f"Blocked: {hostname} resolves to private/loopback address {ip_str}",
                None,
            )
        if resolved_ip is None:
            resolved_ip = str(ip_str)

    return None, resolved_ip


# ─── DNS Rebinding Protection — IP Pinning ─────────────────────
#
# _validate_url resolves DNS once and returns the IP. The request
# carries this IP via attributes. Custom handlers force urllib to
# connect to the validated IP instead of re-resolving, preventing
# DNS rebinding attacks.

_REQ_RESOLVED_IP = "_lucyd_resolved_ip"
_REQ_ORIGINAL_HOST = "_lucyd_original_hostname"


def _extract_port(host_str: str) -> int | None:
    """Extract port from 'host:port' string passed by do_open.

    Handles IPv6 bracket notation: [::1]:8080 → 8080.
    Returns None for default-port URLs (no port suffix).
    """
    i = host_str.rfind(":")
    j = host_str.rfind("]")  # IPv6: [::1]:8080
    if i > j:
        try:
            return int(host_str[i + 1 :])
        except ValueError:
            pass
    return None


def _conn_host(resolved_ip: str) -> str:
    """Bracket an IPv6 literal so http.client parses host:port correctly.

    A bare IPv6 address (contains ':') is split on the last colon by
    ``HTTPConnection._get_hostport``, truncating the host and misreading a
    hextet as the port. IPv4 literals pass through unchanged.
    """
    return f"[{resolved_ip}]" if ":" in resolved_ip else resolved_ip


class _IPPinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection to a pre-resolved IP with correct TLS SNI."""

    def __init__(
        self, resolved_ip: str, original_hostname: str, **kwargs: Any
    ):  # Any justified: forwarded to http.client.HTTPSConnection
        super().__init__(_conn_host(resolved_ip), **kwargs)
        self._sni_hostname = original_hostname

    def connect(self) -> None:
        # TCP connect to the resolved IP
        http.client.HTTPConnection.connect(self)
        # TLS handshake with the original hostname for SNI + cert verification
        server_hostname = self._tunnel_host if self._tunnel_host else self._sni_hostname  # type: ignore[attr-defined]  # CPython internal
        self.sock = self._context.wrap_socket(  # type: ignore[attr-defined]  # CPython internal
            self.sock,
            server_hostname=server_hostname,
        )


class _IPPinnedHTTPHandler(urllib.request.HTTPHandler):
    """HTTP handler that connects to the pre-resolved IP on the request."""

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        resolved_ip = getattr(req, _REQ_RESOLVED_IP, None)
        if not resolved_ip:
            return super().http_open(req)
        return self.do_open(
            lambda host, **kw: http.client.HTTPConnection(
                _conn_host(resolved_ip),
                port=_extract_port(host),
                **kw,
            ),
            req,
        )


class _IPPinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS handler that connects to the pre-resolved IP on the request."""

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        resolved_ip = getattr(req, _REQ_RESOLVED_IP, None)
        original_hostname = getattr(req, _REQ_ORIGINAL_HOST, None)
        if not resolved_ip or not original_hostname:
            return super().https_open(req)
        return self.do_open(
            lambda host, **kw: _IPPinnedHTTPSConnection(
                resolved_ip,
                original_hostname,
                port=_extract_port(host),
                **kw,
            ),
            req,
        )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that validates each hop for SSRF and pins the new IP."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        error, resolved_ip = _validate_url(newurl)
        if error:
            raise urllib.error.URLError(f"Redirect blocked: {error}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and resolved_ip:
            parsed = urllib.parse.urlparse(newurl)
            setattr(new_req, _REQ_RESOLVED_IP, resolved_ip)
            setattr(new_req, _REQ_ORIGINAL_HOST, parsed.hostname)
        return new_req


_safe_opener = urllib.request.build_opener(
    _IPPinnedHTTPHandler,
    _IPPinnedHTTPSHandler,
    _SafeRedirectHandler,
)


async def tool_web_search(query: str, count: int = 10) -> str:
    """Search the web via Brave Search API."""
    if not _search_api_key:
        return "Error: No search API key configured"

    params = urllib.parse.urlencode({"q": query, "count": count})

    base_url = _search_api_url or _PROVIDER_URLS.get(_search_provider, "")
    if not base_url:
        return f"Error: Unknown search provider: {_search_provider!r} (set [tools.web_search] api_url)"

    url = f"{base_url}?{params}"
    if _search_provider == "brave":
        req = urllib.request.Request(
            url,
            headers={  # noqa: S310 — URL from config (web_search_api_url) or provider default
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": _search_api_key,
            },
        )
    else:
        req = urllib.request.Request(
            url,
            headers={  # noqa: S310 — URL from config (web_search_api_url)
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "Authorization": f"Bearer {_search_api_key}",
            },
        )

    start = time.monotonic()
    try:
        resp: http.client.HTTPResponse = await run_blocking(
            _safe_opener.open, req, timeout=_search_timeout
        )
        body = resp.read()
        # Handle gzip
        if resp.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        data = json.loads(body.decode("utf-8"))
    # The ways a search request fails: an HTTP error status (Brave's 422 for
    # an unknown key, 429 over the plan's rate), a refused, reset or blocked
    # connection, TLS, a timeout, a body that is no gzip (all OSError), a
    # broken response (HTTPException), a body that is no UTF-8 or no JSON
    # (ValueError). Anything else is a defect: ToolRegistry.execute logs its
    # traceback.
    except (OSError, http.client.HTTPException, ValueError) as e:
        return f"Error: Search failed: {e}"

    # The provider bills every request it answers, one with no results too.
    # MeteringDB.record logs a failed write and returns, so metering never
    # fails the search.
    if _metering and _search_cost_per_1k_requests > 0:
        await _metering.record(
            session_id=dispatching_session(),
            model=_METERED_AS,
            provider=_search_provider,
            usage=Usage(),
            cost_rates=[],
            call_type=_METERED_AS,
            latency_ms=int((time.monotonic() - start) * 1000),
            cost_override=_search_cost_per_1k_requests / _PRICED_REQUESTS,
            currency=_search_cost_currency,
            converter=_converter,
        )

    results = data.get("web", {}).get("results", [])
    if not results:
        return "No results found."

    output = []
    for r in results[:count]:
        title = r.get("title", "")
        url_str = r.get("url", "")
        snippet = r.get("description", "")
        output.append(f"**{title}**\n{url_str}\n{snippet}")

    return wrap_untrusted(f"web_search:{query}", "\n\n".join(output))


class _HTMLToText(HTMLParser):
    """Simple HTML→text converter preserving structure."""

    def __init__(self) -> None:
        super().__init__()
        self._result: list[str] = []
        self._skip = False
        self._in_pre = False
        self.text_chars = 0
        self.has_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = True
            if tag == "script":
                self.has_script = True
        elif tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._result.append("\n")
        elif tag == "a":
            href = dict(attrs).get("href", "")
            if href:
                self._result.append(f" [{href}] ")
        elif tag == "pre":
            self._in_pre = True
            self._result.append("\n```\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = False
        elif tag == "pre":
            self._in_pre = False
            self._result.append("\n```\n")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._result.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.text_chars += len(data.strip())
            if self._in_pre:
                self._result.append(data)
            else:
                self._result.append(data.strip() + " " if data.strip() else "")

    def get_text(self) -> str:
        text = "".join(self._result)
        # Collapse multiple blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


# The bytes web_fetch reads of a response, whatever max_chars asks for back.
# A page carries its head, styles and scripts before its body: pages whose
# read stops at 4 x max_chars (helpers pass max_chars 5,000-50,000) commonly
# run 0.1-2 MB, and most give their text within 2 MB (the rest are script
# frames). The HTML parse of a 2 MB page takes a fraction of a second.
_READ_LIMIT_BYTES = 4 * 1024 * 1024

# The bytes web_fetch reads of a PDF. A PDF keeps its index at its end, so one
# cut short does not open at all: PDFs commonly run from tens of KB to several
# MB (an 84-page, 6.7 MB one fails at a 4 MiB cut and reads whole in about
# 2 s, its reader at under 50 MB). The bytes are parsed in the
# reader child, never in the daemon (tools.pdf.read_pdf).
_PDF_READ_LIMIT_BYTES = 32 * 1024 * 1024

# A page whose readable text stays under this many characters came back as a
# frame (a title, a navigation bar, a "please enable JavaScript" stub), not as
# its content. Measured over real fetches: frames and bot walls carried 6–257
# characters, pages with their content 1,195 and more. A genuinely tiny page
# (example.com, 170) lands below it too, which is why the script-frame note
# leaves the verdict to the model instead of asserting one.
_FRAME_TEXT_CHARS = 500


def _frame_note(
    text_chars: int, has_script: bool, body_bytes: int, read_stopped: bool
) -> str:
    """The tool's own word on an HTML page that gave it almost no text, or ``""``.

    Two causes, named apart: the read stopped at its limit before the page's
    body, or the whole page was read and its scripts build the content in the
    browser. A short page that carries no script is simply short.
    """
    if text_chars >= _FRAME_TEXT_CHARS:
        return ""
    if read_stopped:
        return (
            f"[web_fetch stopped reading this page after {body_bytes:,} bytes and "
            f"found only {text_chars} characters of text in that part. The rest of "
            "the page is NOT in this result.]"
        )
    if has_script:
        return (
            f"[Only {text_chars} characters of text came back from this page "
            f"({body_bytes:,} bytes of HTML). web_fetch does not run JavaScript, so a "
            "page that builds its content in the browser comes back as its frame "
            "alone: if the text below is only a title or navigation, the page's "
            "content is NOT in this result.]"
        )
    return ""


def _is_pdf(content_type: str, body: bytes) -> bool:
    """A PDF by its type, or by its header under whatever type the server names."""
    return content_type.split(";", 1)[
        0
    ].strip().lower() == "application/pdf" or body.startswith(b"%PDF-")


def _pdf_cut_note(body_bytes: int) -> str:
    """The tool's own word on a PDF whose read stopped at the limit: its end, where the index sits, is missing."""
    return (
        f"[web_fetch read only the first {body_bytes:,} bytes of this PDF, its read limit. "
        "Pages past them are NOT in this result.]"
    )


async def tool_web_fetch(url: str, max_chars: int = 50000) -> str:
    """Fetch a URL and convert HTML to readable text."""
    try:
        wire_url = _wire_url(url)
    except ValueError:
        return f"Error: Invalid URL: {url}"
    # Validate URL for SSRF — resolve DNS once and pin the IP of the host sent
    error, resolved_ip = _validate_url(wire_url)
    if error:
        return f"Error: {error}"

    try:
        req = urllib.request.Request(
            wire_url,
            headers={  # noqa: S310 — URL validated by _validate_url() (scheme + SSRF); _safe_opener validates redirects
                "User-Agent": "Mozilla/5.0 (compatible; Lucyd/1.0)",
            },
        )
        # Pin connection to the validated IP (prevents DNS rebinding)
        parsed = urllib.parse.urlparse(wire_url)
        setattr(req, _REQ_RESOLVED_IP, resolved_ip)
        setattr(req, _REQ_ORIGINAL_HOST, parsed.hostname)
        resp: http.client.HTTPResponse = await run_blocking(
            _safe_opener.open, req, timeout=_fetch_timeout
        )
        content_type = resp.headers.get("Content-Type", "")
        # Bounded, so a hostile or compromised host cannot OOM the daemon by
        # streaming an oversized body; max_chars bounds the text returned. Off
        # the event loop like the open: a slow host sends megabytes slowly.
        body = await run_blocking(resp.read, _READ_LIMIT_BYTES)
        is_pdf = _is_pdf(content_type, body)
        if is_pdf and len(body) >= _READ_LIMIT_BYTES:
            body += await run_blocking(resp.read, _PDF_READ_LIMIT_BYTES - len(body))
        read_stopped = len(body) >= (
            _PDF_READ_LIMIT_BYTES if is_pdf else _READ_LIMIT_BYTES
        )

        note = ""
        if is_pdf:
            # Parsed in pdf_read's reader child, never here: a PDF is outside input.
            note = _pdf_cut_note(len(body)) if read_stopped else ""
            said = f"{note}\n" if note else ""
            try:
                text = await read_pdf(
                    body, "", tool="web_fetch", name=parsed.hostname or url
                )
            except TimeoutError as e:
                return f"{said}Error: Cannot read the PDF at {url}: {e}"
            except ReaderCrashed as e:
                # The last line of a parse of outside bytes can quote them.
                return (
                    f"{said}Error: Cannot read the PDF at {url}; the reader's last line:\n"
                    + wrap_untrusted(url, str(e))
                )
        else:
            # Handle encoding
            charset = "utf-8"
            if "charset=" in content_type:
                charset = content_type.split("charset=")[-1].split(";")[0].strip()

            text = body.decode(charset, errors="replace")

            # Scrub NUL bytes — Postgres `text` cannot store U+0000, and binary
            # leakage (e.g. an image served at a non-HTML URL) reaches here intact
            # because U+0000 is a valid Unicode codepoint that errors="replace"
            # passes through. asyncpg.bind_execute would otherwise crash the
            # daemon on persistence (UntranslatableCharacterError).
            text = text.replace("\x00", "")

            # If HTML, convert to text
            if "html" in content_type.lower() or text.strip().startswith("<"):
                parser = _HTMLToText()
                parser.feed(text)
                text = parser.get_text()
                note = _frame_note(
                    parser.text_chars, parser.has_script, len(body), read_stopped
                )
                if note:
                    log.info(
                        "web_fetch: %s gave only %d chars of text in %d bytes%s",
                        parsed.hostname,
                        parser.text_chars,
                        len(body),
                        " (read limit)" if read_stopped else "",
                    )

        if len(text) > max_chars:
            text = text[:max_chars] + f"\n[truncated at {max_chars} chars]"

        fenced = wrap_untrusted(url, str(text))
        return f"{note}\n{fenced}" if note else fenced
    # The ways a fetch fails: an HTTP error status, a refused, reset or blocked
    # connection, TLS, a timeout (all OSError: URLError, HTTPError, the
    # redirect guard's URLError), a broken response (HTTPException), a URL
    # urllib cannot send (ValueError), a charset Python does not know
    # (LookupError).
    # Anything else is a defect: ToolRegistry.execute logs its traceback.
    except (OSError, http.client.HTTPException, ValueError, LookupError) as e:
        return f"Error fetching {url}: {e}"


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="web_search",
        description="Search the web. Returns titles, URLs, and snippets.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "count": {
                    "type": "integer",
                    "description": "Number of results (default: 10)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
        function=tool_web_search,
    ),
    ToolSpec(
        name="web_fetch",
        description=(
            "Fetch a URL and return its content as readable text. "
            "Cannot fetch private/local network URLs (192.168.*, 10.*, 127.*, etc.)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to fetch"},
                "max_chars": {
                    "type": "integer",
                    "description": "Max chars to return (default: 50000)",
                    "default": 50000,
                },
            },
            "required": ["url"],
        },
        function=tool_web_fetch,
    ),
]
