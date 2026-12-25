"""Two-tier auth: HTTP Basic for human dashboard routes, X-API-Key for machines."""
import hmac

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

import app.config as config

_basic = HTTPBasic(auto_error=False)


def ct_equal(a: str, b: str) -> bool:
    """Constant-time UTF-8 string comparison; handles non-ASCII header bytes
    without raising TypeError."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def check_dashboard_basic_auth(credentials: HTTPBasicCredentials | None) -> bool:
    """Return True iff DASHBOARD_PASSWORD is configured and Basic credentials match.

    Always fail-closed when DASHBOARD_PASSWORD is unset (never honors
    ALLOW_UNAUTHENTICATED_DASHBOARD).
    """
    password = config.DASHBOARD_PASSWORD
    if not password or credentials is None:
        return False
    user = config.DASHBOARD_USER or "admin"
    # Constant-time compare BOTH fields; evaluate both to avoid early-out timing leaks.
    u_ok = ct_equal(credentials.username, user)
    p_ok = ct_equal(credentials.password, password)
    return u_ok and p_ok


def require_dashboard_auth(credentials: HTTPBasicCredentials | None = Depends(_basic)):
    """Enforce HTTP Basic Auth on human-facing routes. Reads creds FRESH from
    app.config each call (so tests can monkeypatch). Fails closed with 503 when
    DASHBOARD_PASSWORD is unset unless ALLOW_UNAUTHENTICATED_DASHBOARD is
    explicitly enabled for local development."""
    password = config.DASHBOARD_PASSWORD
    if not password:
        if config.ALLOW_UNAUTHENTICATED_DASHBOARD:
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dashboard authentication is not configured",
        )
    if not check_dashboard_basic_auth(credentials):
        _unauthorized()


def _unauthorized():
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Basic"},  # makes the browser show its login dialog
    )


def require_api_key(x_api_key: str = Header(default="", alias="X-API-Key")):
    """Shared machine auth. Constant-time; fail-closed when STATS_API_KEY unset."""
    expected = config.STATS_API_KEY
    if not expected or not ct_equal(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid API key")


def require_read_key(x_api_key: str = Header(default="", alias="X-API-Key")):
    """Read-only machine auth: STATS_API_KEY or READ_API_KEY. Constant-time,
    both compared every call; an unset key never matches (fail-closed)."""
    ingest, read = config.STATS_API_KEY, config.READ_API_KEY
    ok_ingest = bool(ingest) and ct_equal(x_api_key, ingest)
    ok_read = bool(read) and ct_equal(x_api_key, read)
    if not (ok_ingest or ok_read):
        raise HTTPException(status_code=401, detail="Invalid API key")
