"""Challenge 4: naive RAG over policies/.

ingest: read every policies/*.md -> fixed-size chunks (~500 tokens, 50 overlap) -> embed with
        nomic-embed-text -> FAISS inner-product index over normalised vectors (= cosine similarity).
ask:    embed the question -> top-k chunks -> prompt the model to answer ONLY from them, citing
        [file#n] for every claim, or reply "not in the documents".

Deliberately naive (Ch05 improves it): no structure awareness, no keyword search, no reranking,
no query rewriting. The question is embedded exactly as typed.

Idempotency: a chunk's id is "<file>#<n>" and the index is rebuilt from the current files on
every ingest, so the same chunk can never be stored twice. Embeddings are cached by content
hash, so unchanged chunks are not re-embedded.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

import faiss
import numpy as np
import ollama

from desk.config import DATA_DIR, settings

NOT_FOUND = "not in the documents"
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.-]+\.md#\d+)\]")

RAG_SYSTEM_PROMPT = f"""You are Desk, the customer-operations assistant for Meridian Supply Co., \
a B2B distributor of industrial supplies in India.

Answer the question using ONLY the numbered context passages from Meridian's policy documents.
Rules:
- Every sentence that states a fact must end with the citation of the passage it came from, \
in square brackets exactly as given, e.g. [returns-policy-2025.md#1]. Cite several if needed.
- Do not use outside knowledge. Do not guess numbers, dates, fees or contact details.
- If the passages do not contain the answer, reply with exactly: {NOT_FOUND}
- Be concise."""


@dataclass
class Chunk:
    id: str        # "returns-policy-2025.md#1"
    source: str    # "returns-policy-2025.md"
    n: int         # 1-based position within the file
    text: str
    sha: str       # content hash, for the embedding cache


@dataclass
class Hit:
    chunk: Chunk
    score: float   # cosine similarity, -1..1


# --------------------------------------------------------------------------- chunking

def chunk_text(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    """Fixed-size chunks by an approximate token count (~4 characters per token).

    Boundaries snap back to the nearest whitespace so words are not split, but nothing else is
    respected: headings, paragraphs and tables are cut wherever the size limit falls.
    """
    size, overlap = size_tokens * 4, overlap_tokens * 4
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            ws = text.rfind(" ", start + size // 2, end)
            nl = text.rfind("\n", start + size // 2, end)
            end = max(ws, nl) if max(ws, nl) > start else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        nxt = end - overlap
        sp = text.find(" ", nxt)  # start the overlap on a word boundary
        start = sp + 1 if 0 <= sp < end else nxt
    return [c for c in chunks if c]


def load_chunks() -> list[Chunk]:
    out = []
    for path in sorted((DATA_DIR / "policies").glob("*.md")):
        for i, text in enumerate(chunk_text(path.read_text(), settings.chunk_tokens, settings.chunk_overlap), 1):
            out.append(Chunk(id=f"{path.name}#{i}", source=path.name, n=i, text=text,
                             sha=hashlib.sha256(text.encode()).hexdigest()[:16]))
    return out


# --------------------------------------------------------------------------- embeddings & store

def _client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, timeout=settings.timeout_seconds)


def embed(texts: list[str], kind: str) -> np.ndarray:
    """nomic-embed-text expects a task prefix: 'search_document: ' or 'search_query: '."""
    resp = _client().embed(model=settings.embed_model, input=[f"{kind}: {t}" for t in texts])
    v = np.asarray(resp.embeddings, dtype="float32")
    faiss.normalize_L2(v)
    return v


def _paths():
    d = settings.vector_dir
    return d, d / "index.faiss", d / "chunks.json", d / "embeddings.npy"


def ingest(log=print) -> dict:
    d, index_path, meta_path, emb_path = _paths()
    old: dict[str, Chunk] = {}
    old_vecs: dict[str, np.ndarray] = {}
    if meta_path.exists() and emb_path.exists():
        prev = [Chunk(**c) for c in json.loads(meta_path.read_text())]
        vecs = np.load(emb_path)
        old = {c.id: c for c in prev}
        old_vecs = {c.sha: vecs[i] for i, c in enumerate(prev)}

    chunks = load_chunks()
    todo = [c for c in chunks if c.sha not in old_vecs]
    if todo:
        log(f"embedding {len(todo)} new/changed chunk(s) with {settings.embed_model}...")
        new = embed([c.text for c in todo], "search_document")
        old_vecs.update({c.sha: new[i] for i, c in enumerate(todo)})
    vectors = np.stack([old_vecs[c.sha] for c in chunks]).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    d.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    np.save(emb_path, vectors)
    meta_path.write_text(json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False))

    ids = {c.id for c in chunks}
    stats = {
        "files": len({c.source for c in chunks}),
        "chunks": len(chunks),
        "added": sum(1 for c in chunks if c.id not in old),
        "updated": sum(1 for c in chunks if c.id in old and old[c.id].sha != c.sha),
        "unchanged": sum(1 for c in chunks if c.id in old and old[c.id].sha == c.sha),
        "removed": sum(1 for i in old if i not in ids),
        "index_size": index.ntotal,
    }
    return stats


class Store:
    def __init__(self) -> None:
        _, index_path, meta_path, _ = _paths()
        if not index_path.exists():
            raise FileNotFoundError("no index yet - run: desk ingest")
        self.index = faiss.read_index(str(index_path))
        self.chunks = [Chunk(**c) for c in json.loads(meta_path.read_text())]

    def search(self, query: str, k: int) -> list[Hit]:
        q = embed([query], "search_query")
        scores, idx = self.index.search(q, min(k, len(self.chunks)))
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]


# --------------------------------------------------------------------------- prompting

def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits)


def rag_user_message(question: str, hits: list[Hit]) -> str:
    return f"Context passages:\n\n{build_context(hits)}\n\n---\nQuestion: {question}"


def check_citations(answer: str, hits: list[Hit]) -> list[str]:
    """Problems with the answer's citations (empty list = fine)."""
    if NOT_FOUND in answer.lower():
        return []
    cited = CITATION_RE.findall(answer)
    if not cited:
        return ["answer has no citations"]
    allowed = {h.chunk.id for h in hits}
    return [f"cites {c}, which was not retrieved" for c in cited if c not in allowed]


def format_hits(hits: list[Hit], width: int = 160) -> str:
    lines = []
    for rank, h in enumerate(hits, 1):
        preview = " ".join(h.chunk.text.split())[:width]
        lines.append(f"  {rank}. {h.score:.3f}  [{h.chunk.id}]  {preview}...")
    return "\n".join(lines)
