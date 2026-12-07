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
    # Challenge 2: conversation
    num_ctx: int = int(os.getenv("DESK_NUM_CTX", "8192"))                  # model context window we ask Ollama for
    history_token_limit: int = int(os.getenv("DESK_HISTORY_TOKENS", "3000"))  # sliding-window budget for history
    pin_first_message: bool = os.getenv("DESK_PIN_FIRST", "1") == "1"      # stretch: keep first user message
    sessions_dir: Path = ROOT / "sessions"
    # Challenge 3: structured outputs
    extract_timeout_seconds: float = float(os.getenv("DESK_EXTRACT_TIMEOUT_SECONDS", "300"))
    max_repairs: int = int(os.getenv("DESK_MAX_REPAIRS", "2"))
    results_dir: Path = ROOT / "results"
    # Challenge 4: naive RAG
    chunk_tokens: int = int(os.getenv("DESK_CHUNK_TOKENS", "500"))
    chunk_overlap: int = int(os.getenv("DESK_CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("DESK_TOP_K", "5"))
    vector_dir: Path = ROOT / "vectorstore"
    # Challenge 5: advanced RAG
    chunking: str = os.getenv("DESK_CHUNKING", "structure")                 # fixed | structure
    max_section_tokens: int = int(os.getenv("DESK_MAX_SECTION_TOKENS", "600"))
    rerank_model: str = os.getenv("DESK_RERANK_MODEL", "ms-marco-MiniLM-L-12-v2")
    rewrite_mode: str = os.getenv("DESK_REWRITE", "concat")                  # concat | llm


settings = Settings()
