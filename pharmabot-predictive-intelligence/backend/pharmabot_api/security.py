"""One operator role: reading is open, every action needs a signed session token."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from .settings import settings

_FALLBACK_SECRET = secrets.token_hex(32)  # sessions end with the process if none is configured
_attempts: dict[str, deque[float]] = defaultdict(deque)
MAX_ATTEMPTS, PER_SECONDS = 5, 60
MAX_CLIENTS = 10_000


def _sign(body: str) -> str:
    key = (settings().session_secret or _FALLBACK_SECRET).encode()
    digest = hmac.new(key, body.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def login(password: str, client: str) -> str:
    expected = settings().operator_password
    if not expected:
        raise HTTPException(503, "Operator actions are disabled: OPERATOR_PASSWORD is not set")
    now = time.monotonic()
    if len(_attempts) > MAX_CLIENTS:  # forget clients whose last attempt is long ago
        for old in [c for c, t in _attempts.items() if not t or now - t[-1] > PER_SECONDS]:
            del _attempts[old]
    tries = _attempts[client]
    while tries and now - tries[0] > PER_SECONDS:
        tries.popleft()
    if len(tries) >= MAX_ATTEMPTS:
        raise HTTPException(429, "Too many attempts, wait a minute")
    if not hmac.compare_digest(password.encode(), expected.encode()):
        tries.append(now)
        raise HTTPException(401, "Wrong password")
    tries.clear()
    body = f"operator.{int(time.time()) + settings().session_hours * 3600}"
    return f"{body}.{_sign(body)}"


def verify(token: str) -> bool:
    body, _, signature = token.rpartition(".")
    if not body or not hmac.compare_digest(signature.encode(), _sign(body).encode()):
        return False
    return int(body.split(".")[1]) > time.time()


def operator(authorization: Annotated[str, Header()] = "") -> str:
    if not verify(authorization.removeprefix("Bearer ")):
        raise HTTPException(401, "Sign in as operator first")
    return "operator"


Operator = Annotated[str, Depends(operator)]
