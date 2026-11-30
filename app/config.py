"""Runtime configuration, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "").strip())
    model: str = field(default_factory=lambda: os.getenv("AUTUMN_MODEL", "claude-haiku-5-5"))
    max_tokens: int = field(default_factory=lambda: _int("AUTUMN_MAX_TOKENS", 1500))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("AUTUMN_DB", BASE_DIR / "data" / "autumn.db")))
    seed_dir: Path = BASE_DIR / "seed_docs"
    static_dir: Path = BASE_DIR / "static"

    # Retrieval
    chunk_chars: int = field(default_factory=lambda: _int("AUTUMN_CHUNK_CHARS", 900))
    chunk_overlap: int = field(default_factory=lambda: _int("AUTUMN_CHUNK_OVERLAP", 150))
    top_k: int = field(default_factory=lambda: _int("AUTUMN_TOP_K", 6))
    history_turns: int = field(default_factory=lambda: _int("AUTUMN_HISTORY_TURNS", 6))

    # Limits (keep a public demo cheap and safe)
    max_upload_mb: int = field(default_factory=lambda: _int("AUTUMN_MAX_UPLOAD_MB", 10))
    max_docs_per_workspace: int = field(default_factory=lambda: _int("AUTUMN_MAX_DOCS", 25))
    chat_rate_limit: int = field(default_factory=lambda: _int("AUTUMN_CHAT_RATE", 20))  # messages / window
    upload_rate_limit: int = field(default_factory=lambda: _int("AUTUMN_UPLOAD_RATE", 20))
    rate_window_s: int = field(default_factory=lambda: _int("AUTUMN_RATE_WINDOW", 300))

    @property
    def demo_mode(self) -> bool:
        return not self.anthropic_api_key


def get_settings() -> Settings:
    return Settings()
