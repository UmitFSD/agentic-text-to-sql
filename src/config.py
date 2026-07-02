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


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    judge_model: str
    db_path: str
    max_agent_turns: int
    max_rows_to_model: int
    max_query_limit: int
    enable_pii_redaction: bool

    @classmethod
    def load(cls) -> "Settings":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and set it.")
        agent_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return cls(
            openai_api_key=key,
            openai_model=agent_model,
            judge_model=os.getenv("JUDGE_MODEL", agent_model),
            db_path=os.getenv("DB_PATH", "data/sales.db"),
            max_agent_turns=int(os.getenv("MAX_AGENT_TURNS", "8")),
            max_rows_to_model=int(os.getenv("MAX_ROWS_TO_MODEL", "20")),
            max_query_limit=int(os.getenv("MAX_QUERY_LIMIT", "1000")),
            enable_pii_redaction=_env_bool("ENABLE_PII_REDACTION", True),
        )
