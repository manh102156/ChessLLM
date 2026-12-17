"""Xác thực tài khoản gọn nhẹ (PBKDF2-SHA256 + HMAC token) và tính toán Elo chuẩn."""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Optional

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,20}$")
_TOKEN_TTL_SEC = 30 * 24 * 3600  # 30 ngày
_PBKDF2_ITERS = 200_000


def _get_secret_key() -> bytes:
    env_key = os.environ.get("CHESSLLM_SECRET_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8")

    # Nếu deploy có DATABASE_URL (Neon/Render), dẫn xuất khóa ổn định để token không mất khi server ngủ đông
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if db_url:
        return hashlib.sha256(f"chessllm-jwt::{db_url}".encode("utf-8")).digest()

    # Fallback local: lưu khóa bí mật vào data/.secret_key
    key_file = Path("data/.secret_key")
    try:
        key_file.parent.mkdir(parents=True, exist_ok=True)
        if key_file.exists():
            raw = key_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw.encode("utf-8")
        generated = secrets.token_hex(32)
        key_file.write_text(generated, encoding="utf-8")
        return generated.encode("utf-8")
    except OSError:
        return b"chessllm-local-ephemeral-secret"


def validate_username(username: str) -> str:
    cleaned = (username or "").strip()
    if not _USERNAME_RE.match(cleaned):
        raise ValueError(
            "Tên đăng nhập dài 3–20 ký tự, chỉ gồm chữ cái, số và ký tự _ . -"
        )
    return cleaned


def validate_password(password: str) -> str:
    if not password or len(password) < 6 or len(password) > 72:
        raise ValueError("Mật khẩu phải từ 6 đến 72 ký tự.")
    return password


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERS
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters_s, salt, hex_digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), iters
        )
        return hmac.compare_digest(dk.hex(), hex_digest)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def create_access_token(user_id: str, username: str) -> str:
    now = int(time.time())
    payload = {
        "sub": user_id,
        "usr": username,
        "iat": now,
        "exp": now + _TOKEN_TTL_SEC,
    }
    body = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    sig = _b64url_encode(
        hmac.new(_get_secret_key(), body.encode("ascii"), hashlib.sha256).digest()
    )
    return f"{body}.{sig}"


def verify_access_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token or "." not in token:
        return None
    try:
        body, sig = token.split(".", 1)
        expected = _b64url_encode(
            hmac.new(_get_secret_key(), body.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if not payload.get("sub"):
            return None
        return payload
    except Exception:
        return None


def extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def calculate_elo_delta(
    rating_a: int, rating_b: int, score_a: float, k_factor: int = 32
) -> int:
    """Tính thay đổi Elo chuẩn theo công thức Arpad Elo (score_a: 1.0 thắng, 0.5 hòa, 0.0 thua)."""
    expected = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    return int(round(k_factor * (score_a - expected)))
