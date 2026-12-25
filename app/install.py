"""GET /install.sh — the unauthenticated one-command install bootstrap.

Serves client/bootstrap.sh with the __TOKENFOLD_URL__ placeholder swapped for
the request's own external base URL, so

    curl -fsSL https://<server>/install.sh | bash -s -- --token 'tk_XXXX'

onboards a new machine against whatever host served the script. Unauthenticated
on purpose: the script carries ZERO secrets. The ingest token is passed by the
operator on the curl command line — it is never baked into the served body.
"""

import ipaddress
import logging
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

router = APIRouter()
logger = logging.getLogger(__name__)

# Resolved repo-root-relative, the same way app/main.py resolves static/, so it
# works in the container and in local dev regardless of the process CWD. Module
# level (not per-request) so tests can monkeypatch it to exercise the 503 path.
BOOTSTRAP_PATH = Path(__file__).resolve().parent.parent / "client" / "bootstrap.sh"

# The placeholder inside bootstrap.sh, replaced with the live base URL at serve
# time. A raw copy fetched straight from GitHub keeps the placeholder and the
# script's own guard treats it as "no baked default".
_URL_PLACEHOLDER = "__TOKENFOLD_URL__"

_ALLOWED_SCHEMES = frozenset({"http", "https"})
# Strict RFC 1123 hostname (no quotes, shell metacharacters, slashes, or spaces).
_HOSTNAME_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
_IPV6_HOST_RE = re.compile(r"^\[([0-9A-Fa-f:]+)\](?::([0-9]{1,5}))?$")
_HOST_PORT_RE = re.compile(r"^([^:]+)(?::([0-9]{1,5}))?$")


def _validate_host(host: str) -> str:
    """Validate Host/netloc strictly against hostname, IPv4, or bracketed IPv6
    plus an optional 1..65535 port so untrusted headers can never inject shell
    syntax into /install.sh or the dashboard install command."""
    if not host or len(host) > 255:
        raise HTTPException(status_code=400, detail="invalid host header")
    m6 = _IPV6_HOST_RE.fullmatch(host)
    if m6:
        addr, port_s = m6.group(1), m6.group(2)
        try:
            ipaddress.IPv6Address(addr)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid host header")
        if port_s is not None and not (1 <= int(port_s) <= 65535):
            raise HTTPException(status_code=400, detail="invalid host port")
        return host
    m = _HOST_PORT_RE.fullmatch(host)
    if not m:
        raise HTTPException(status_code=400, detail="invalid host header")
    name, port_s = m.group(1), m.group(2)
    if not _HOSTNAME_RE.fullmatch(name):
        raise HTTPException(status_code=400, detail="invalid host header")
    if port_s is not None and not (1 <= int(port_s) <= 65535):
        raise HTTPException(status_code=400, detail="invalid host port")
    return host


def external_base_url(request: Request) -> str:
    """The public base URL the client used to reach us (e.g. 'https://usage.example.com').

    Single source of truth for both /install.sh (URL baked into the served
    script) and the dashboard's install-command button. The container runs
    uvicorn WITHOUT --proxy-headers, so request.url.scheme is always 'http'
    behind Caddy; trust Caddy's X-Forwarded-Proto for the real scheme, taking
    the FIRST value in case a proxy chain appended more hops. Direct local hits
    carry no such header and correctly fall back to the request scheme. No
    trailing slash — callers append their own path.
    """
    forwarded = request.headers.get("x-forwarded-proto")
    scheme = (forwarded.split(",")[0].strip() if forwarded else request.url.scheme).lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise HTTPException(status_code=400, detail="invalid forwarded scheme")
    raw_host = request.headers.get("host")
    host = _validate_host(raw_host if raw_host is not None else request.url.netloc)
    return f"{scheme}://{host}"


@router.get("/install.sh", include_in_schema=False)
async def install_sh(request: Request) -> PlainTextResponse:
    try:
        script = BOOTSTRAP_PATH.read_text()
    except OSError:
        # A missing bootstrap.sh is a broken image, not a client error: log it
        # loudly (so monitoring notices) and 503 rather than 404 or a blank 200.
        logger.error("bootstrap script missing at %s", BOOTSTRAP_PATH, exc_info=True)
        raise HTTPException(status_code=503, detail="install script unavailable")

    baked = script.replace(_URL_PLACEHOLDER, external_base_url(request))
    return PlainTextResponse(
        baked,
        media_type="text/x-shellscript",
        headers={"Cache-Control": "no-store"},
    )
