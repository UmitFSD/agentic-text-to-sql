"""Central configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_csv_set(name: str) -> frozenset[str]:
    raw = os.getenv(name, "")
    parts = [p.strip().lower() for p in raw.split(",")]
    return frozenset(p for p in parts if p)


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    db_path: str
    max_agent_turns: int
    max_rows_to_model: int
    max_query_limit: int
    enable_pii_redaction: bool
    table_allowlist: frozenset[str]

    @classmethod
    def load(cls) -> "Settings":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and set it.")
        return cls(
            openai_api_key=key,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            db_path=os.getenv("DB_PATH", "data/sales.db"),
            max_agent_turns=int(os.getenv("MAX_AGENT_TURNS", "8")),
            max_rows_to_model=int(os.getenv("MAX_ROWS_TO_MODEL", "20")),
            max_query_limit=int(os.getenv("MAX_QUERY_LIMIT", "1000")),
            enable_pii_redaction=_env_bool("ENABLE_PII_REDACTION", True),
            table_allowlist=_env_csv_set("TABLE_ALLOWLIST"),
        )
