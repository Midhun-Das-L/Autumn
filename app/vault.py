"""Secret handling.

Secrets (API keys, admin tokens) are resolved from, in order of priority:

1. Process environment variables          — e.g. Render "Environment" settings, `docker run -e`
2. Secret files                           — `/etc/secrets/<NAME>` (Render Secret Files),
                                            `/run/secrets/<NAME>` (Docker / Compose / Swarm secrets),
                                            or a directory set via `AUTUMN_SECRETS_DIR`
3. A local `.env` file in the project root — for development only; it is git-ignored

Values are wrapped in :class:`Secret`, whose ``repr``/``str`` are masked, so a
secret can never leak through logging, tracebacks or JSON responses by
accident. A logging filter additionally redacts anything that *looks* like a
key. The browser never receives a secret — only a boolean "configured" flag.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_NAMES = ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "AUTUMN_ADMIN_TOKEN")

# Patterns that look like credentials — redacted from every log record.
_KEY_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),  # Anthropic
    re.compile(r"\b(?:pa|al)-[A-Za-z0-9_\-]{16,}"),  # Voyage AI / MongoDB model API
    re.compile(r"(?i)(authorization:\s*bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(x-api-key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9._\-]{8,}"),
]


class Secret:
    """A string wrapper that refuses to print itself."""

    __slots__ = ("_value", "name", "source")

    def __init__(self, value: str, name: str = "secret", source: str = "unset"):
        self._value = (value or "").strip()
        self.name = name
        self.source = source

    def get(self) -> str:
        """Explicitly reveal the value — only call this at the point of use."""
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def masked(self) -> str:
        v = self._value
        if not v:
            return "<unset>"
        return f"{v[:6]}…{v[-4:]}" if len(v) > 14 else "••••"

    def __repr__(self) -> str:
        return f"Secret({self.name}={self.masked()}, source={self.source})"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:  # constant-time comparison
        if isinstance(other, Secret):
            other = other._value
        if not isinstance(other, str) or not self._value:
            return False
        return hmac.compare_digest(self._value.encode(), other.encode())

    def __hash__(self) -> int:
        return hash(self.name)

    # Make accidental serialisation fail loudly instead of leaking
    def __reduce__(self):
        raise TypeError("Secrets cannot be pickled")


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        val = val.split(" #", 1)[0].strip().strip("'\"")
        values[key] = val
    return values


def _secret_dirs() -> list[Path]:
    dirs = []
    if os.getenv("AUTUMN_SECRETS_DIR"):
        dirs.append(Path(os.environ["AUTUMN_SECRETS_DIR"]))
    dirs += [Path("/etc/secrets"), Path("/run/secrets")]
    return dirs


def load_secret(name: str, dotenv: dict[str, str] | None = None) -> Secret:
    if os.getenv(name, "").strip():
        return Secret(os.environ[name], name, "environment")
    for d in _secret_dirs():
        f = d / name
        try:
            if f.is_file():
                return Secret(f.read_text(encoding="utf-8").strip(), name, f"file:{d}")
        except OSError:
            continue
    dotenv = _read_dotenv(BASE_DIR / ".env") if dotenv is None else dotenv
    if dotenv.get(name, "").strip():
        return Secret(dotenv[name], name, ".env")
    return Secret("", name, "unset")


def load_dotenv_settings() -> None:
    """Load *non-secret* settings from .env into os.environ (without overriding)."""
    for key, val in _read_dotenv(BASE_DIR / ".env").items():
        if key not in SECRET_NAMES and key not in os.environ:
            os.environ[key] = val


def redact(text: str) -> str:
    for pat in _KEY_PATTERNS:
        text = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "[REDACTED]", text)
    return text


class RedactingFilter(logging.Filter):
    """Scrubs credential-looking strings from every log message and argument."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover
            return True
        clean = redact(msg)
        if clean != msg:
            record.msg, record.args = clean, ()
        return True


def install_log_redaction() -> None:
    f = RedactingFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(f)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "autumn", "httpx", "anthropic"):
        logging.getLogger(name).addFilter(f)


def check_admin(token_header: str | None, admin: Secret) -> bool:
    """Bearer-token check for admin endpoints (constant-time)."""
    if not admin or not token_header:
        return False
    token = token_header.removeprefix("Bearer ").strip()
    return admin == token
