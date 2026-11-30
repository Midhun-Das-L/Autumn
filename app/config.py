"""Runtime configuration.

* Secrets come from :mod:`app.vault` (env vars, secret files or .env) and are
  wrapped so they can't be printed.
* Every RAG technique has a default on/off switch here (``AUTUMN_FEATURE_*``)
  and can also be toggled per request from the UI (see ``PipelineOptions``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from .vault import Secret, load_dotenv_settings, load_secret

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv_settings()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PipelineOptions:
    """Which techniques run for a request. Defaults come from env, the UI can override."""

    hybrid: bool = True  # 04 keyword + vector fusion
    rewrite: bool = True  # 06 query rewriting
    decompose: bool = True  # 07 query decomposition
    hyde: bool = True  # 08 hypothetical document embeddings
    rerank: bool = True  # 09 reranking
    small_to_big: bool = True  # 10 return parent sections
    compress: bool = True  # 11 context compression
    graph: bool = True  # 12 GraphRAG
    agentic: bool = True  # 13 agent decides when/how to search
    evaluate: bool = True  # 14/15 faithfulness + context precision

    @classmethod
    def from_env(cls) -> "PipelineOptions":
        return cls(**{f.name: _bool(f"AUTUMN_FEATURE_{f.name.upper()}", f.default) for f in fields(cls)})

    def merged(self, overrides: dict | None) -> "PipelineOptions":
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in (overrides or {}).items():
            if k in data and isinstance(v, bool):
                data[k] = v
        return PipelineOptions(**data)

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class Settings:
    # ---- secrets (never logged, never sent to the browser)
    anthropic_api_key: Secret = field(default_factory=lambda: load_secret("ANTHROPIC_API_KEY"))
    voyage_api_key: Secret = field(default_factory=lambda: load_secret("VOYAGE_API_KEY"))
    admin_token: Secret = field(default_factory=lambda: load_secret("AUTUMN_ADMIN_TOKEN"))

    # ---- models
    model: str = field(default_factory=lambda: os.getenv("AUTUMN_MODEL", "claude-haiku-5-5"))
    helper_model: str = field(default_factory=lambda: os.getenv("AUTUMN_HELPER_MODEL", os.getenv("AUTUMN_MODEL", "claude-haiku-5-5")))
    max_tokens: int = field(default_factory=lambda: _int("AUTUMN_MAX_TOKENS", 1500))
    embedder: str = field(default_factory=lambda: os.getenv("AUTUMN_EMBEDDER", "auto"))  # auto|voyage|fastembed|hashing
    voyage_embed_model: str = field(default_factory=lambda: os.getenv("AUTUMN_VOYAGE_EMBED_MODEL", "voyage-4-lite"))
    voyage_rerank_model: str = field(default_factory=lambda: os.getenv("AUTUMN_VOYAGE_RERANK_MODEL", "rerank-2.5-lite"))
    fastembed_model: str = field(default_factory=lambda: os.getenv("AUTUMN_FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    # ---- storage
    db_path: Path = field(default_factory=lambda: Path(os.getenv("AUTUMN_DB", BASE_DIR / "data" / "autumn.db")))
    seed_dir: Path = BASE_DIR / "seed_docs"
    static_dir: Path = BASE_DIR / "static"

    # ---- chunking (01) + small-to-big (10)
    parent_chars: int = field(default_factory=lambda: _int("AUTUMN_PARENT_CHARS", 1800))
    child_chars: int = field(default_factory=lambda: _int("AUTUMN_CHILD_CHARS", 420))
    child_overlap: int = field(default_factory=lambda: _int("AUTUMN_CHILD_OVERLAP", 80))

    # ---- retrieval
    candidates: int = field(default_factory=lambda: _int("AUTUMN_CANDIDATES", 50))  # 09: first-stage candidates handed to the scorer
    top_k: int = field(default_factory=lambda: _int("AUTUMN_TOP_K", 5))  # → best 5
    min_similarity: float | None = field(default_factory=lambda: float(os.environ["AUTUMN_MIN_SIMILARITY"]) if os.getenv("AUTUMN_MIN_SIMILARITY") else None)
    rerank_keep_ratio: float = field(default_factory=lambda: _float("AUTUMN_RERANK_KEEP_RATIO", 0.6))
    rrf_k: int = field(default_factory=lambda: _int("AUTUMN_RRF_K", 60))
    context_token_budget: int = field(default_factory=lambda: _int("AUTUMN_CONTEXT_TOKENS", 2200))  # 11
    history_turns: int = field(default_factory=lambda: _int("AUTUMN_HISTORY_TURNS", 6))
    agent_max_steps: int = field(default_factory=lambda: _int("AUTUMN_AGENT_MAX_STEPS", 4))
    faithfulness_threshold: float = field(default_factory=lambda: _float("AUTUMN_FAITHFULNESS_THRESHOLD", 0.5))
    llm_judge: bool = field(default_factory=lambda: _bool("AUTUMN_LLM_JUDGE", False))  # 14: Claude-as-judge (extra cost)
    llm_graph: bool = field(default_factory=lambda: _bool("AUTUMN_LLM_GRAPH", False))  # 12: LLM triple extraction at ingest

    # ---- limits (keep a public demo cheap and safe)
    max_upload_mb: int = field(default_factory=lambda: _int("AUTUMN_MAX_UPLOAD_MB", 10))
    max_docs_per_workspace: int = field(default_factory=lambda: _int("AUTUMN_MAX_DOCS", 25))
    chat_rate_limit: int = field(default_factory=lambda: _int("AUTUMN_CHAT_RATE", 20))
    upload_rate_limit: int = field(default_factory=lambda: _int("AUTUMN_UPLOAD_RATE", 20))
    rate_window_s: int = field(default_factory=lambda: _int("AUTUMN_RATE_WINDOW", 300))

    pipeline: PipelineOptions = field(default_factory=PipelineOptions.from_env)

    @property
    def demo_mode(self) -> bool:
        return not self.anthropic_api_key

    def public_status(self) -> dict:
        """What the browser may know about secrets: only whether they are configured."""
        return {
            "anthropic": bool(self.anthropic_api_key),
            "voyage": bool(self.voyage_api_key),
            "admin": bool(self.admin_token),
        }


def get_settings() -> Settings:
    return Settings()
