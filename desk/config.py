"""Settings loaded from environment variables (and .env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model: str = os.getenv("DESK_MODEL", "qwen3:4b")
    embed_model: str = os.getenv("DESK_EMBED_MODEL", "nomic-embed-text")
    timeout_seconds: float = float(os.getenv("DESK_TIMEOUT_SECONDS", "120"))
    max_retries: int = int(os.getenv("DESK_MAX_RETRIES", "3"))
    input_cost_per_mtok: float = float(os.getenv("DESK_INPUT_COST_PER_MTOK", "0"))
    output_cost_per_mtok: float = float(os.getenv("DESK_OUTPUT_COST_PER_MTOK", "0"))


settings = Settings()
