"""Retrieval-augmented generation over policies/ and the catalog.

Challenge 4 built the naive version: fixed-size chunks, dense search, top-k, answer with citations.
Challenge 5 adds, one switch at a time (see RetrievalConfig), each kept only if it moves the metric
(`desk rag-eval` prints the ablation table):

  chunking="structure"  split on headings, keep tables whole, prepend a context header
                        (document, section, effective date, what it supersedes); one chunk per catalog row
  hybrid                BM25 keyword search + dense vectors, merged with reciprocal rank fusion
  rerank                take 20 candidates, rerank with a cross-encoder (FlashRank MiniLM), keep k
  rewrite               turn a follow-up + chat history into a standalone search query (LLM)
  latest_only           drop chunks from documents superseded by a newer effective date

Idempotent ingest: chunk IDs are "<file>#<n>" (catalog rows: "catalog.csv#<SKU>") and each index is
rebuilt from the current files every time, so nothing is stored twice. Embeddings are cached by
content hash across both chunking strategies.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import date

import faiss
import numpy as np
import ollama

from desk.config import DATA_DIR, ROOT, settings

NOT_FOUND = "not in the documents"
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.-]+\.(?:md|csv)#[A-Za-z0-9-]+)\]")

RAG_SYSTEM_PROMPT = f"""You are Desk, the customer-operations assistant for Meridian Supply Co., \
a B2B distributor of industrial supplies in India.

Answer the question using ONLY the context passages from Meridian's policy documents and product catalog.
Each passage starts with its citation in square brackets and a header naming the document, its \
effective date, and any older document it supersedes.
Rules:
- Every sentence that states a fact must end with the citation of the passage it came from, \
exactly as given, e.g. [returns-policy-2025.md#3] or [catalog.csv#MS-VLV-0200].
- If passages from different versions of a policy disagree, follow the one with the LATEST effective \
date and say so, naming that document and its effective date.
- If a passage says its document supersedes an older one, mention that the answer comes from the \
newer document.
- Do not use outside knowledge. Do not guess numbers, dates, fees or contact details.
- If the passages do not contain the answer, reply with exactly: {NOT_FOUND}
- Be concise."""

REWRITE_PROMPT = """Rewrite the user's LAST message as one standalone search query for Meridian Supply Co.'s \
policy documents and product catalog. Use the conversation to fill in what the message refers to \
(the topic, product or policy being discussed). Keep SKUs, order IDs, amounts and numbers exactly. \
If the message is already standalone, return it unchanged.
Output only the query, on one line, with no quotes and no explanation."""


# --------------------------------------------------------------------------- data model

@dataclass
class Chunk:
    id: str                 # "returns-policy-2025.md#3" or "catalog.csv#MS-VLV-0200"
    source: str             # file name
    n: int                  # position within the file (1-based)
    text: str               # what is embedded, searched and shown to the model (includes header)
    sha: str                # content hash, for the embedding cache
    kind: str = "policy"    # policy | catalog
    doc_id: str = ""
    title: str = ""
    section: str = ""
    effective_date: str = ""
    superseded_by: str = ""  # file name of the newer version, if any


@dataclass
class Hit:
    chunk: Chunk
    score: float            # meaning depends on the stage: cosine, RRF score or rerank score


@dataclass
class RetrievalConfig:
    chunking: str = "structure"   # fixed | structure
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True
    latest_only: bool = True
    k: int = 5
    candidates: int = 20          # pool size for hybrid fusion and reranking

    @classmethod
    def naive(cls, k: int = 4) -> "RetrievalConfig":
        """The Challenge 4 pipeline."""
        return cls(chunking="fixed", hybrid=False, rerank=False, rewrite=False, latest_only=False, k=k)

    def label(self) -> str:
        on = [n for n in ("hybrid", "rerank", "rewrite", "latest_only") if getattr(self, n)]
        return f"{self.chunking} chunks" + (" + " + " + ".join(on) if on else "")


@dataclass
class RetrievalResult:
    hits: list[Hit]
    query: str                     # the query actually searched (after rewriting)
    rewritten: bool = False
    dropped_superseded: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- loading documents

def parse_frontmatter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def _policy_docs() -> list[tuple[str, dict, str, str]]:
    """[(file, meta, body, raw_text)] with meta['superseded_by'] filled in."""
    docs = []
    for path in sorted((DATA_DIR / "policies").glob("*.md")):
        raw = path.read_text()
        meta, body = parse_frontmatter(raw)
        docs.append((path.name, meta, body, raw))
    # Family = doc_id without its trailing year (POL-RET-2024 and POL-RET-2025 -> POL-RET).
    # Within a family, every document except the one with the latest effective date (not in the
    # future) is superseded by it.
    today = date.today().isoformat()
    families: dict[str, list] = {}
    for d in docs:
        fam = re.sub(r"-\d{4}$", "", d[1].get("doc_id", d[0]))
        families.setdefault(fam, []).append(d)
    for members in families.values():
        live = [d for d in members if d[1].get("effective_date", "") <= today]
        if len(live) < 2:
            continue
        newest = max(live, key=lambda d: d[1].get("effective_date", ""))
        for d in live:
            if d is not newest:
                d[1]["superseded_by"] = newest[0]
                newest[1].setdefault("supersedes", []).append(
                    f"{d[1].get('title', d[0])} ({d[0]}, effective {d[1].get('effective_date')})")
    return docs


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _est_tokens(text: str) -> int:
    return len(text) // 4


# --------------------------------------------------------------------------- chunking: fixed (Ch04)

def chunk_text(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    """Fixed-size chunks by an approximate token count (~4 characters per token), snapped to whitespace.
    Headings, paragraphs and tables are cut wherever the size limit falls."""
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
        sp = text.find(" ", nxt)
        start = sp + 1 if 0 <= sp < end else nxt
    return [c for c in chunks if c]


def fixed_chunks() -> list[Chunk]:
    out = []
    for file, meta, _body, raw in _policy_docs():
        for i, t in enumerate(chunk_text(raw, settings.chunk_tokens, settings.chunk_overlap), 1):
            out.append(Chunk(id=f"{file}#{i}", source=file, n=i, text=t, sha=_sha(t), doc_id=meta.get("doc_id", ""),
                             title=meta.get("title", ""), effective_date=meta.get("effective_date", ""),
                             superseded_by=meta.get("superseded_by", "")))
    raw = (DATA_DIR / "catalog.csv").read_text()
    for i, t in enumerate(chunk_text(raw, settings.chunk_tokens, settings.chunk_overlap), 1):
        out.append(Chunk(id=f"catalog.csv#{i}", source="catalog.csv", n=i, text=t, sha=_sha(t), kind="catalog",
                         title="Product catalog"))
    return out


# --------------------------------------------------------------------------- chunking: structure-aware (Ch05)

def _blocks(lines: list[str]) -> list[str]:
    """Group lines into paragraphs; consecutive table lines ('|...') always stay one block."""
    blocks, cur, in_table = [], [], False
    for ln in lines:
        is_table = ln.lstrip().startswith("|")
        if (not ln.strip() and not in_table) or (cur and is_table != in_table):
            if cur:
                blocks.append("\n".join(cur))
            cur = [] if not ln.strip() else [ln]
            in_table = is_table
            continue
        cur.append(ln)
        in_table = is_table
    if cur:
        blocks.append("\n".join(cur))
    return [b for b in blocks if b.strip()]


def _header(meta: dict, file: str, section: str) -> str:
    sup = meta.get("supersedes")
    parts = [f"Document: {meta.get('title', file)} ({file}, {meta.get('doc_id', '')})",
             f"Effective: {meta.get('effective_date', 'unknown')}"]
    if sup:
        parts.append("Supersedes: " + "; ".join(sup))
    if meta.get("superseded_by"):
        parts.append(f"SUPERSEDED BY {meta['superseded_by']}")
    return " | ".join(parts) + f"\nSection: {section}\n"


def structure_chunks() -> list[Chunk]:
    out = []
    max_tokens = settings.max_section_tokens
    for file, meta, body, _raw in _policy_docs():
        sections: list[tuple[str, list[str]]] = []
        title = meta.get("title", file)
        for ln in body.strip().splitlines():
            if ln.startswith("# "):
                title = ln[2:].strip()
                continue
            if ln.startswith("## "):
                sections.append((ln[3:].strip(), []))
            else:
                if not sections:
                    sections.append(("Introduction", []))
                sections[-1][1].append(ln)
        n = 0
        for name, lines in sections:
            # pack whole blocks (paragraphs / tables) into pieces of at most max_tokens; a table is never split
            pieces, cur = [], []
            for b in _blocks(lines):
                if cur and _est_tokens("\n\n".join(cur + [b])) > max_tokens:
                    pieces.append(cur)
                    cur = []
                cur.append(b)
            if cur:
                pieces.append(cur)
            for p in pieces:
                n += 1
                text = _header(meta, file, name) + "\n" + "\n\n".join(p)
                out.append(Chunk(id=f"{file}#{n}", source=file, n=n, text=text, sha=_sha(text),
                                 doc_id=meta.get("doc_id", ""), title=title, section=name,
                                 effective_date=meta.get("effective_date", ""),
                                 superseded_by=meta.get("superseded_by", "")))
    with open(DATA_DIR / "catalog.csv", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            text = (f"Document: Product catalog (catalog.csv)\nSection: {row['category']}\n\n"
                    f"SKU {row['sku']}: {row['name']}. Category: {row['category']}. "
                    f"Unit price: ₹{int(row['unit_price']):,} per {row['unit']}. Stock: {row['stock']} units. "
                    f"Hazardous: {row['hazardous']}. Specs: {row['specs']}.")
            out.append(Chunk(id=f"catalog.csv#{row['sku']}", source="catalog.csv", n=i, text=text, sha=_sha(text),
                             kind="catalog", title="Product catalog", section=row["category"]))
    return out


CHUNKERS = {"fixed": fixed_chunks, "structure": structure_chunks}


# --------------------------------------------------------------------------- embeddings

def _client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, timeout=settings.timeout_seconds)


def embed(texts: list[str], kind: str) -> np.ndarray:
    """nomic-embed-text expects a task prefix: 'search_document: ' or 'search_query: '."""
    vecs = []
    for i in range(0, len(texts), 64):
        resp = _client().embed(model=settings.embed_model, input=[f"{kind}: {t}" for t in texts[i:i + 64]])
        vecs.extend(resp.embeddings)
    v = np.asarray(vecs, dtype="float32")
    faiss.normalize_L2(v)
    return v


class _EmbedCache:
    def __init__(self) -> None:
        self.path_v = settings.vector_dir / "embed_cache.npy"
        self.path_k = settings.vector_dir / "embed_cache.json"
        self.vecs: dict[str, np.ndarray] = {}
        if self.path_v.exists() and self.path_k.exists():
            keys = json.loads(self.path_k.read_text())
            arr = np.load(self.path_v)
            self.vecs = {k: arr[i] for i, k in enumerate(keys)}

    def get_many(self, chunks: list[Chunk], log=print) -> np.ndarray:
        todo = [c for c in chunks if c.sha not in self.vecs]
        if todo:
            log(f"embedding {len(todo)} new/changed chunk(s) with {settings.embed_model}...")
            new = embed([c.text for c in todo], "search_document")
            self.vecs.update({c.sha: new[i] for i, c in enumerate(todo)})
        return np.stack([self.vecs[c.sha] for c in chunks]).astype("float32")

    def save(self, keep: set[str]) -> None:
        keys = [k for k in self.vecs if k in keep]
        settings.vector_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.path_v, np.stack([self.vecs[k] for k in keys]) if keys else np.zeros((0, 768), "float32"))
        self.path_k.write_text(json.dumps(keys))


# --------------------------------------------------------------------------- BM25 (keyword search)

_STOP = set("a an and are as at be by can do does for from has have how i if in is it its of on or our "
            "the their them there this to was we what when where which who will with you your".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words; a hyphenated identifier such as ms-vlv-0200 is kept whole AND split into parts,
    so an exact SKU matches one rare token while 'vlv' still matches."""
    out = []
    for tok in re.findall(r"[a-z0-9₹][a-z0-9.,₹]*(?:-[a-z0-9.,₹]+)*", text.lower()):
        tok = tok.strip(".,")
        if not tok or tok in _STOP:
            continue
        out.append(tok)
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p and p not in _STOP)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tfs), dtype="float32")
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            out[i] = s
        return out


# --------------------------------------------------------------------------- index (one per chunking strategy)

def _index_dir(chunking: str):
    return settings.vector_dir / chunking


def ingest(chunking: str | None = None, log=print) -> dict:
    """Build (or rebuild) the index for one chunking strategy. Safe to re-run."""
    chunking = chunking or settings.chunking
    d = _index_dir(chunking)
    meta_path = d / "chunks.json"
    old = {c["id"]: c["sha"] for c in json.loads(meta_path.read_text())} if meta_path.exists() else {}

    chunks = CHUNKERS[chunking]()
    cache = _EmbedCache()
    vectors = cache.get_many(chunks, log)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    d.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(d / "index.faiss"))
    meta_path.write_text(json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False))
    # keep cached vectors for chunks in ANY index, so switching strategies doesn't re-embed
    keep = {c.sha for c in chunks}
    for other in CHUNKERS:
        p = _index_dir(other) / "chunks.json"
        if other != chunking and p.exists():
            keep |= {c["sha"] for c in json.loads(p.read_text())}
    cache.save(keep)

    ids = {c.id: c.sha for c in chunks}
    return {
        "chunking": chunking,
        "files": len({c.source for c in chunks}),
        "chunks": len(chunks),
        "added": sum(1 for i in ids if i not in old),
        "updated": sum(1 for i, s in ids.items() if i in old and old[i] != s),
        "unchanged": sum(1 for i, s in ids.items() if old.get(i) == s),
        "removed": sum(1 for i in old if i not in ids),
        "index_size": index.ntotal,
    }


class Index:
    _cache: dict[str, "Index"] = {}

    def __init__(self, chunking: str) -> None:
        d = _index_dir(chunking)
        if not (d / "index.faiss").exists():
            raise FileNotFoundError(f"no {chunking} index yet - run: desk ingest")
        self.chunking = chunking
        self.faiss = faiss.read_index(str(d / "index.faiss"))
        self.chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        self.bm25 = BM25([c.text for c in self.chunks])

    @classmethod
    def load(cls, chunking: str) -> "Index":
        if chunking not in cls._cache:
            cls._cache[chunking] = cls(chunking)
        return cls._cache[chunking]

    def dense(self, query: str, n: int) -> list[Hit]:
        scores, idx = self.faiss.search(embed([query], "search_query"), min(n, len(self.chunks)))
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]

    def keyword(self, query: str, n: int) -> list[Hit]:
        s = self.bm25.scores(query)
        order = np.argsort(-s)[:n]
        return [Hit(self.chunks[i], float(s[i])) for i in order if s[i] > 0]


def rrf(lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for hits in lists:
        for rank, h in enumerate(hits, 1):
            scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + 1 / (k + rank)
            by_id[h.chunk.id] = h.chunk
    return [Hit(by_id[i], s) for i, s in sorted(scores.items(), key=lambda x: -x[1])]


# --------------------------------------------------------------------------- reranking & rewriting

_ranker = None


def rerank(query: str, hits: list[Hit], k: int) -> list[Hit]:
    global _ranker
    if not hits:
        return hits
    from flashrank import Ranker, RerankRequest
    if _ranker is None:
        _ranker = Ranker(model_name=settings.rerank_model, cache_dir=str(ROOT / ".models"), max_length=512)
    out = _ranker.rerank(RerankRequest(query=query, passages=[{"id": i, "text": h.chunk.text}
                                                              for i, h in enumerate(hits)]))
    return [Hit(hits[r["id"]].chunk, float(r["score"])) for r in out[:k]]


def rewrite_query(message: str, history: list[dict], model: str | None = None) -> str:
    """Follow-up + recent history -> standalone search query.

    DESK_REWRITE=concat (default): prepend the previous user question to the follow-up. Instant, and
    it carries the topic ("warranty period for pumps") into a query like "and for PPE?".
    DESK_REWRITE=llm: ask the model to write the standalone query. Better wording, but qwen3:4b on
    CPU spends 3-6+ minutes reasoning per rewrite, which is unusable interactively.
    """
    if settings.rewrite_mode != "llm":
        prev = [m["content"] for m in history if m["role"] == "user"]
        return f"{prev[-1]} {message}" if prev else message
    from desk.llm import complete
    turns = [m for m in history if m["role"] in ("user", "assistant")][-6:]
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in turns)
    a = complete([{"role": "system", "content": REWRITE_PROMPT},
                  {"role": "user", "content": f"Conversation:\n{convo}\n\nLast message: {message}"}],
                 model=model, temperature=0, log=lambda _m: None)
    q = a.text.strip().splitlines()[0].strip().strip('"').strip() if a.text.strip() else ""
    return q or message


# --------------------------------------------------------------------------- the retriever

class Retriever:
    def __init__(self, cfg: RetrievalConfig | None = None) -> None:
        self.cfg = cfg or RetrievalConfig(k=settings.top_k)
        self.index = Index.load(self.cfg.chunking)

    def search(self, query: str, history: list[dict] | None = None, rewritten: str | None = None) -> RetrievalResult:
        cfg = self.cfg
        q, did_rewrite = query, False
        if cfg.rewrite and history:
            q = rewritten or rewrite_query(query, history)
            did_rewrite = q != query

        pool = cfg.candidates if (cfg.rerank or cfg.hybrid or cfg.latest_only) else cfg.k
        if cfg.hybrid:
            hits = rrf([self.index.dense(q, cfg.candidates), self.index.keyword(q, cfg.candidates)])
        else:
            hits = self.index.dense(q, pool)

        dropped = []
        if cfg.latest_only:
            dropped = sorted({h.chunk.id for h in hits if h.chunk.superseded_by})
            hits = [h for h in hits if not h.chunk.superseded_by]

        if cfg.rerank:
            hits = rerank(q, hits[:cfg.candidates], cfg.k)
        return RetrievalResult(hits=hits[:cfg.k], query=q, rewritten=did_rewrite, dropped_superseded=dropped)


def config_from_flags(naive: bool = False, k: int | None = None, **off) -> RetrievalConfig:
    """CLI helper: naive=True gives the Ch04 pipeline; no_<step>=True switches one step off."""
    if naive:
        return RetrievalConfig.naive(k or 4)
    cfg = RetrievalConfig(chunking=settings.chunking, k=k or settings.top_k)
    return replace(cfg, **{name: False for name in ("hybrid", "rerank", "rewrite", "latest_only")
                           if off.get(f"no_{name}")})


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


def supersession_note(answer: str, res: RetrievalResult) -> str:
    """If superseded chunks were dropped and the answer cites the newer document, say so explicitly.

    The prompt asks the model to mention it, but qwen3:4b mostly doesn't, so the guarantee lives in
    code: "answered from the newer document, and the answer says so" (Ch05 Done when).
    """
    if not res.dropped_superseded or NOT_FOUND in answer.lower():
        return ""
    cited = {c.split("#")[0] for c in CITATION_RE.findall(answer)}
    by_source = {h.chunk.source: h.chunk for h in res.hits}
    notes = []
    for newer in sorted(cited & set(by_source)):
        older = sorted({d.split("#")[0] for d in res.dropped_superseded})
        c = by_source[newer]
        if c.effective_date:
            notes.append(f"Source note: answered from {newer} (effective {c.effective_date}), which supersedes "
                         f"{', '.join(older)}; the older document was not used.")
    return "\n".join(notes)


def _preview(c: Chunk) -> str:
    body = c.text.split("\n", 2)[-1] if c.text.startswith("Document:") else c.text
    return " ".join(body.split())


def format_hits(hits: list[Hit], width: int = 140) -> str:
    return "\n".join(f"  {r}. {h.score:.3f}  [{h.chunk.id}]  {_preview(h.chunk)[:width]}..."
                     for r, h in enumerate(hits, 1))
