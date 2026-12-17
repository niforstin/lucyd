#!/usr/bin/env python3
"""Email bridge — IMAP polling → daemon HTTP API → SMTP reply.

Polls an IMAP mailbox for unread emails, sends them to the daemon,
and replies via SMTP.

Every IMAP command here addresses messages by UID, and every fetch is a
``BODY.PEEK`` so that nothing but ``_mark_seen`` sets ``\\Seen``: a message
whose handling fails keeps the flag the search selects it by, and the next
poll offers it again.

Run:  python3 channels/email_bridge.py
Config: [email] section in lucyd.toml (path from LUCYD_CONFIG env var).
"""

from __future__ import annotations

import asyncio
import base64
import email
import email.utils
import imaplib
import logging
import mimetypes
import os
import smtplib
import sys
from email import encoders
from email.message import Message
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web

# Put the parent dir (/app in container) on sys.path so `channels` imports
# resolve. Running this file as a script puts its own directory there, never
# the parent — and the launchers add `-P`, which drops even that.
_app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

from channels.bridge_outbound_server import build_outbound_app  # noqa: E402
from hardening import set_non_dumpable  # noqa: E402

log = logging.getLogger("bridge.email")

# ─── Config (defaults — overridden by load_config) ──────────────

# The framework's own default for [http] port, so a config that names no port
# still lands the bridge where the daemon is.
DEFAULT_HTTP_PORT = 8100

# The daemon runs beside this process (same container in the reference image),
# so the bridge dials loopback whatever address [http] host binds.
URL = f"http://127.0.0.1:{DEFAULT_HTTP_PORT}"
# Name of the env var holding the daemon's bearer — [http] token_env, the same
# variable the daemon reads, so inbound calls and the /send listener agree with it.
HTTP_TOKEN_ENV = "LUCYD_HTTP_TOKEN"
IMAP_HOST = ""
SMTP_HOST = ""
USER = ""
PASSWORD = ""
# Names of the env vars the mailbox login comes from — [email] user_env and
# password_env. Kept beside the values so a start-up failure can name the
# variable the operator has to set, which is not a key in the TOML.
USER_ENV = "LUCYD_EMAIL_USER"
PASSWORD_ENV = "LUCYD_EMAIL_PASSWORD"
FOLDER = "INBOX"
POLL_INTERVAL = 60
FROM_ADDR = ""
IMAP_PORT = 0
SMTP_PORT = 0
SECURITY = "ssl"  # "ssl" or "starttls"
ALLOWED_SENDERS: list[str] = []  # lowercased; matched against the parsed From: address
# True only for [email] allow_all = true with an empty allowed_senders; the
# per-message filter then forwards every sender into the owner's session.
ALLOW_ALL = False
USER_ADDRESS = ""  # proactive-outbound destination ([email] user_address)


def load_config() -> None:
    """Load bridge config from the [email] and [http] sections of lucyd.toml.

    [http] is the daemon's own section: the bridge reads it so it dials the port
    the daemon binds and sends the bearer the daemon compares against.
    """
    global \
        URL, \
        HTTP_TOKEN_ENV, \
        IMAP_HOST, \
        SMTP_HOST, \
        USER, \
        PASSWORD, \
        FOLDER, \
        USER_ENV, \
        PASSWORD_ENV, \
        POLL_INTERVAL, \
        FROM_ADDR, \
        IMAP_PORT, \
        SMTP_PORT, \
        SECURITY, \
        ALLOWED_SENDERS, \
        ALLOW_ALL, \
        USER_ADDRESS

    import tomllib

    config_path = os.environ.get("LUCYD_CONFIG", "")
    if not config_path:
        sys.exit("LUCYD_CONFIG environment variable is not set.")

    path = Path(config_path)
    if not path.exists():
        sys.exit(f"Config file not found: {config_path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    em = data.get("email")
    if not em:
        sys.exit(f"No [email] section in {config_path}")

    http = data.get("http", {})
    URL = f"http://127.0.0.1:{http.get('port', DEFAULT_HTTP_PORT)}"
    HTTP_TOKEN_ENV = http.get("token_env", "")

    IMAP_HOST = em.get("imap_host", "")
    SMTP_HOST = em.get("smtp_host", "")
    # ``or`` rather than a get default: an explicit empty user_env would
    # otherwise send the login lookup to os.environ[""], which no shell can set.
    USER_ENV = em.get("user_env") or "LUCYD_EMAIL_USER"
    PASSWORD_ENV = em.get("password_env") or "LUCYD_EMAIL_PASSWORD"
    USER = os.environ.get(USER_ENV, "")
    PASSWORD = os.environ.get(PASSWORD_ENV, "")
    FOLDER = em.get("folder", FOLDER)
    POLL_INTERVAL = em.get("poll_interval", POLL_INTERVAL)
    FROM_ADDR = em.get("from_address", "") or USER
    IMAP_PORT = em.get("imap_port", IMAP_PORT)
    SMTP_PORT = em.get("smtp_port", SMTP_PORT)
    SECURITY = em.get("security", SECURITY)
    # The daemon files every inbound message under the owner's user session, so
    # a sender the bridge forwards gets the owner's memory and tools: accepting
    # everyone has to be asked for by name.
    ALLOWED_SENDERS = [s.lower() for s in em.get("allowed_senders", [])]
    allow_all = em.get("allow_all") is True
    ALLOW_ALL = allow_all and not ALLOWED_SENDERS
    if ALLOWED_SENDERS:
        if allow_all:
            log.warning(
                "[email] allow_all is ignored: allowed_senders is set, so only its "
                "%d address(es) are accepted",
                len(ALLOWED_SENDERS),
            )
        log.warning(
            "[email] allowed_senders is matched against the From: address, which the "
            "sender writes and this bridge does not authenticate (no SPF/DKIM/DMARC "
            "check): mail forging a listed address reaches the owner's session unless "
            "the receiving mail server rejects it"
        )
    elif ALLOW_ALL:
        log.warning(
            "[email] allow_all = true: every sender is accepted and lands in the "
            "owner's session, with its memory and tools"
        )
    else:
        log.error(
            "Refusing to start: [email] allowed_senders is empty and allow_all is not "
            'true in %s. Set allowed_senders = ["<your address>"], or allow_all = true '
            "to accept every sender into the owner's session",
            config_path,
        )
        sys.exit(1)
    # Proactive-outbound destination. Distinct from allowed_senders (an inbound
    # filter): this is the single address the daemon's /send pushes to. Defaults
    # to the first allowed sender when unset.
    USER_ADDRESS = em.get("user_address", "") or (
        ALLOWED_SENDERS[0] if ALLOWED_SENDERS else ""
    )

    log.info("Loaded email config from %s", config_path)


def _daemon_token() -> str:
    """The daemon's bearer, from the variable ``[http] token_env`` names.

    Read at each use rather than cached: the value is a secret, and a second
    copy in a module global is a second thing to keep out of a traceback.
    """
    return os.environ.get(HTTP_TOKEN_ENV, "") if HTTP_TOKEN_ENV else ""


def _daemon_auth_headers() -> dict[str, str]:
    """Bearer for the daemon's HTTP API — sent on daemon calls only."""
    token = _daemon_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _imap_connect() -> imaplib.IMAP4:
    """Open and authenticate an IMAP connection."""
    imap_args = (IMAP_HOST, IMAP_PORT) if IMAP_PORT else (IMAP_HOST,)
    if SECURITY == "starttls":
        imap: imaplib.IMAP4 = imaplib.IMAP4(*imap_args)
        imap.starttls()
    else:
        imap = imaplib.IMAP4_SSL(*imap_args)
    imap.login(USER, PASSWORD)
    imap.select(FOLDER)
    return imap


def _extract_attachments(msg: Message) -> list[dict[str, str]]:
    """Extract non-text MIME parts as base64-encoded attachment dicts.

    Returns list of {"content_type", "data", "filename"} matching the
    daemon's HTTP attachment format (same as the Telegram bridge).
    """
    attachments: list[dict[str, str]] = []
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        content_type = part.get_content_type()
        disposition = str(part.get("Content-Disposition", ""))
        # Skip text body parts (extracted separately), but keep text files
        # that are explicitly attached
        if (
            content_type in ("text/plain", "text/html")
            and "attachment" not in disposition
        ):
            continue
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes) or not payload:
            continue
        filename = part.get_filename() or "attachment"
        attachments.append(
            {
                "content_type": content_type,
                "data": base64.b64encode(payload).decode(),
                "filename": filename,
            }
        )
    return attachments


def _accepts_sender(from_addr: str) -> bool:
    """Whether the bridge takes mail from ``from_addr`` in.

    ``fetch_and_mark`` asks before it fetches a body, so mail from a sender the
    bridge does not accept costs one header fetch and no attachment download.
    The address is the one in ``From:``, which the sender writes and nothing
    here authenticates — the warning ``load_config`` logs says so.
    """
    if ALLOW_ALL or from_addr.lower() in ALLOWED_SENDERS:
        return True
    log.info("Dropped message from non-allowlisted sender: %s", from_addr)
    return False


def _uids_from_search(data: list[Any]) -> list[str]:
    """The UIDs in a ``UID SEARCH`` answer — one space-separated bytes field.

    RFC 3501 §7.2.5 makes every item an ``nz-number``, so a token that is not
    all digits is a broken answer: drop it rather than send it back as the
    argument of a FETCH or a STORE.
    """
    raw = data[0] if data and isinstance(data[0], bytes) else b""
    tokens = raw.split()
    uids = [token.decode("ascii") for token in tokens if token.isdigit()]
    if len(uids) != len(tokens):
        log.warning(
            "UID SEARCH returned %d non-numeric token(s); ignoring them",
            len(tokens) - len(uids),
        )
    return uids


def _fetch_literal(imap: imaplib.IMAP4, uid: str, item: str) -> bytes | None:
    """Return the literal ``UID FETCH <uid> <item>`` produced, or ``None``.

    imaplib hands the untagged FETCH lines back as a list whose literal-bearing
    entries are ``(prefix, payload)`` tuples, while the closing paren and any
    other untagged data arrive as bare bytes — so the payload is the second half
    of the first tuple, not a fixed index. The leading number of ``prefix`` is
    the *sequence* number (RFC 3501 §6.4.8 puts the UID inside it, as
    ``UID <n>``), which is why the UID is never read back out of a response:
    it is the one passed in.
    """
    typ, data = imap.uid("FETCH", uid, item)
    if typ != "OK":
        log.warning("UID FETCH %s for uid %s answered %s", item, uid, typ)
        return None
    for part in data:
        if isinstance(part, tuple) and len(part) > 1 and isinstance(part[1], bytes):
            return part[1]
    log.warning("UID FETCH %s for uid %s carried no literal", item, uid)
    return None


def _mark_seen(imap: imaplib.IMAP4, uid: str) -> None:
    """Flag one message ``\\Seen`` — the bridge is done with it.

    The only writer of the flag. Every fetch is a ``BODY.PEEK``, which RFC 3501
    §6.4.5 exempts from the implicit set a plain body fetch performs, so a
    message reaches this call only once the bridge has decided it needs no
    further attempt.
    """
    try:
        imap.uid("STORE", uid, "+FLAGS", "\\Seen")
    except (imaplib.IMAP4.error, OSError) as e:
        log.warning("Failed to mark uid %s as read: %s", uid, e)


def _plain_text_body(msg: Message) -> str:
    """The message's plain-text body: the first ``text/plain`` part, else the payload."""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                return (
                    payload.decode("utf-8", errors="replace")
                    if isinstance(payload, bytes)
                    else ""
                )
        return ""
    payload = msg.get_payload(decode=True)
    return (
        payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else ""
    )


def fetch_and_mark(processed_uids: list[str]) -> list[dict[str, Any]]:
    """Fetch the unread mail the allow-list accepts; flag the last batch read.

    One IMAP connection does both. Messages are addressed by UID throughout
    (RFC 3501 §2.3.1.1): a sequence number is renumbered by an EXPUNGE and is
    meaningful only inside the session that learned it, and this bridge opens a
    fresh connection per poll — so a number carried over from the last poll can
    name a different message in this one.

    Returns a list of {uid, from, subject, body, attachments}, ``uid`` being the
    IMAP UID as ASCII digits. The caller hands the ones it has finished with
    back as ``processed_uids`` for the next poll to flag ``\\Seen``; anything it
    does not hand back stays unread and is offered again.
    """
    messages: list[dict[str, Any]] = []
    try:
        imap = _imap_connect()
        try:
            for done_uid in processed_uids:
                _mark_seen(imap, done_uid)

            typ, data = imap.uid("SEARCH", "UNSEEN")
            if typ != "OK":
                log.warning("UID SEARCH UNSEEN answered %s", typ)
                return messages

            for uid in _uids_from_search(data):
                header = _fetch_literal(imap, uid, "(BODY.PEEK[HEADER.FIELDS (FROM)])")
                if header is None:
                    continue
                from_addr = email.utils.parseaddr(
                    BytesParser().parsebytes(header).get("From", ""),
                )[1]
                if not _accepts_sender(from_addr):
                    # Nothing else will look at it, so the flag is set here.
                    _mark_seen(imap, uid)
                    continue

                raw = _fetch_literal(imap, uid, "(BODY.PEEK[])")
                if raw is None:
                    continue
                msg = BytesParser().parsebytes(raw)

                messages.append(
                    {
                        "uid": uid,
                        # The address the filter passed, not a second parse of the
                        # full message: the two headers cannot then disagree.
                        "from": from_addr,
                        "subject": msg.get("Subject", "(no subject)"),
                        "body": _plain_text_body(msg).strip(),
                        "attachments": _extract_attachments(msg)
                        if msg.is_multipart()
                        else [],
                    }
                )
        finally:
            try:
                imap.close()
                imap.logout()
            except (imaplib.IMAP4.error, OSError) as exc:
                log.debug("IMAP cleanup failed: %s", exc)
    except (imaplib.IMAP4.error, OSError) as e:
        log.error("IMAP error: %s", e, exc_info=True)

    return messages


def send_reply(
    to: str,
    subject: str,
    body: str,
    attachments: list[dict[str, str]] | None = None,
) -> None:
    """Send email reply via SMTP, optionally with file attachments.

    Raises on SMTP failure so the caller can handle it (e.g. skip marking
    the email as processed, notify the daemon).
    """
    try:
        if attachments:
            msg: MIMEMultipart | MIMEText = MIMEMultipart("mixed")
            msg.attach(MIMEText(body, "plain", "utf-8"))
            for att in attachments:
                maintype, _, subtype = att.get(
                    "content_type", "application/octet-stream"
                ).partition("/")
                part = MIMEBase(maintype, subtype or "octet-stream")
                part.set_payload(base64.b64decode(att.get("data", "")))
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    "attachment",
                    filename=att.get("filename", "attachment"),
                )
                msg.attach(part)
        else:
            msg = MIMEText(body, "plain", "utf-8")
        msg["From"] = FROM_ADDR
        msg["To"] = to
        msg["Subject"] = subject

        smtp_args = (SMTP_HOST, SMTP_PORT) if SMTP_PORT else (SMTP_HOST,)
        if SECURITY == "starttls":
            with smtplib.SMTP(*smtp_args) as smtp:
                smtp.starttls()
                smtp.login(USER, PASSWORD)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP_SSL(*smtp_args) as smtp:
                smtp.login(USER, PASSWORD)
                smtp.send_message(msg)

        log.info("Reply sent to %s", to)
    except Exception as e:
        log.error("SMTP error: %s", e, exc_info=True)
        raise


# ─── Outbound (proactive /send listener) ─────────────────────────

_SUBJECT_MAX = 60


def _subject_for(text: str) -> str:
    """Synthesize an email subject from the message text.

    Telegram has no subject; email needs one. Use the first line (clipped),
    falling back to a generic line for attachment-only sends.
    """
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first[:_SUBJECT_MAX] if first else "Message from your assistant"


async def send_text(recipient: str, text: str) -> None:
    """Outbound adapter for the /send listener — SMTP a proactive message."""
    await asyncio.get_event_loop().run_in_executor(
        None,
        send_reply,
        recipient,
        _subject_for(text),
        text,
        None,
    )


async def send_attachment(recipient: str, path: str, *, caption: str = "") -> None:
    """Outbound adapter for the /send listener — SMTP an attachment.

    The shared outbound server decodes the attachment to a tempfile and passes
    its path; re-encode it into the dict shape send_reply expects.
    """
    p = Path(path)
    ctype, _enc = mimetypes.guess_type(p.name)
    att = {
        "content_type": ctype or "application/octet-stream",
        "data": base64.b64encode(p.read_bytes()).decode("ascii"),
        "filename": p.name,
    }
    subject = _subject_for(caption) if caption else f"Attachment: {p.name}"
    await asyncio.get_event_loop().run_in_executor(
        None,
        send_reply,
        recipient,
        subject,
        caption,
        [att],
    )


async def _start_outbound_server() -> web.AppRunner:
    """Bind the outbound /send server on the conventional email port.

    Port and attachment cap come from bridge_client.BRIDGE_LIMITS (the single
    source of truth for the bridge contract). The bearer callers must present is
    the daemon's own, from the variable ``[http] token_env`` names, because that
    is the one ``bridge_client.send_to_user`` sends. The recipient is [email]
    user_address, resolved by load_config().
    """
    token = _daemon_token()
    if not token:
        named = HTTP_TOKEN_ENV or "[http] token_env"
        log.error("%s not set; outbound server refusing to start", named)
        raise RuntimeError(f"{named} required for outbound server")
    if not USER_ADDRESS:
        log.error(
            "No [email] user_address (or allowed_senders) configured; "
            "outbound server refusing to start"
        )
        raise RuntimeError("No email user_address configured for proactive outbound")
    from bridge_client import BRIDGE_LIMITS

    limits = BRIDGE_LIMITS["email"]
    app = build_outbound_app(
        token=token,
        recipient=USER_ADDRESS,
        send_text=send_text,
        send_attachment=send_attachment,
        max_attachment_bytes=limits["max_attachment_bytes"],
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", limits["port"])
    await site.start()
    log.info(
        "Email outbound server listening on 127.0.0.1:%d (to=%s)",
        limits["port"],
        USER_ADDRESS,
    )
    return runner


async def poll_loop() -> None:
    """Main loop: fetch unread → POST to daemon → reply via SMTP."""
    log.info("Email bridge started: %s@%s → %s", USER, IMAP_HOST, URL)

    processed_uids: list[str] = []

    async with httpx.AsyncClient(timeout=300, headers=_daemon_auth_headers()) as client:
        while True:
            emails = await asyncio.get_event_loop().run_in_executor(
                None,
                fetch_and_mark,
                processed_uids,
            )
            processed_uids = []

            for msg in emails:
                if not msg["body"] and not msg.get("attachments"):
                    processed_uids.append(msg["uid"])
                    continue

                log.info("Processing email from %s: %s", msg["from"], msg["subject"])

                try:
                    request_body: dict[str, Any] = {
                        "message": msg["body"],
                    }
                    if msg.get("attachments"):
                        request_body["attachments"] = msg["attachments"]

                    resp = await client.post(
                        f"{URL}/api/v1/inbound/email",
                        json=request_body,
                    )
                    if resp.status_code == 202:
                        # The agent has it and its turn runs on past the daemon's
                        # wait: the reply follows through the primary bridge's /send.
                        processed_uids.append(msg["uid"])
                        continue
                    if resp.status_code != 200:
                        # The daemon never saw it — a 503 during shutdown, a 429,
                        # a 413 for an oversized batch. Leaving the UID out of
                        # processed_uids keeps the mail unread for the next poll.
                        log.error(
                            "Daemon returned %d for %s: %s",
                            resp.status_code,
                            msg["from"],
                            resp.text[:200],
                        )
                        continue
                    data = resp.json()
                    reply = data.get("reply", "")
                    outbound_atts: list[dict[str, str]] = data.get("attachments", [])

                    if reply or outbound_atts:
                        subject = msg["subject"]
                        if not subject.lower().startswith("re:"):
                            subject = f"Re: {subject}"
                        try:
                            await asyncio.get_event_loop().run_in_executor(
                                None,
                                send_reply,
                                msg["from"],
                                subject,
                                reply,
                                outbound_atts or None,
                            )
                        except Exception as smtp_err:
                            await _notify_delivery_failure(msg["from"], str(smtp_err))
                            continue  # don't mark UID processed — retry next poll

                    processed_uids.append(msg["uid"])

                except Exception as e:
                    log.error(
                        "Failed to process email from %s: %s",
                        msg["from"],
                        e,
                        exc_info=True,
                    )

            await asyncio.sleep(POLL_INTERVAL)


async def _notify_delivery_failure(recipient: str, detail: str) -> None:
    """POST delivery failure to daemon's /system/event (talker=system, sender=error)."""
    message = f"Email delivery to {recipient} failed: {detail}"
    try:
        async with httpx.AsyncClient(
            timeout=10, headers=_daemon_auth_headers()
        ) as client:
            await client.post(
                f"{URL}/api/v1/system/event",
                json={"message": message, "sender": "error"},
            )
    except Exception as e:
        log.error("Failed to notify daemon of delivery failure: %s", e)


async def main() -> None:
    # This process holds the daemon bearer and the mailbox password in its
    # environment; deny same-uid /proc/environ + ptrace reads before serving.
    set_non_dumpable()

    load_config()
    missing: list[str] = []
    if not IMAP_HOST:
        missing.append("[email] imap_host in lucyd.toml")
    if not SMTP_HOST:
        missing.append("[email] smtp_host in lucyd.toml")
    if not USER:
        missing.append(
            f"the mailbox login in the environment variable ${USER_ENV} "
            "(named by [email] user_env)"
        )
    if not PASSWORD:
        missing.append(
            f"the mailbox password in the environment variable ${PASSWORD_ENV} "
            "(named by [email] password_env)"
        )
    if missing:
        sys.exit(
            "Email bridge cannot start, these are unset: " + "; ".join(missing) + "."
        )
    runner = await _start_outbound_server()
    try:
        await poll_loop()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    asyncio.run(main())
