"""Challenge 5: measure retrieval, then add one technique at a time.

`desk rag-eval` scores six cumulative pipelines on the golden set (data/labels/rag-golden.json)
and writes results/ch05/ablation.md. `--faithfulness N` also generates answers with the final
pipeline for N golden questions and has an LLM judge whether every claim is supported by the
retrieved passages (results/ch05/faithfulness.jsonl). Spot-check some by hand: the judge is the
same small model.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import replace

from pydantic import BaseModel, Field

from desk.config import DATA_DIR, settings
from desk import rag

GOLDEN = DATA_DIR / "labels" / "rag-golden.json"
OUT = settings.results_dir / "ch05"
K = 5
TAGS = ["table", "followup", "conflict", "sku"]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "").lower()).strip()


def load_golden() -> list[dict]:
    return json.loads(GOLDEN.read_text())["questions"]


def ablation_configs() -> list[tuple[str, rag.RetrievalConfig]]:
    base = rag.RetrievalConfig.naive(k=K)
    steps = [("1. baseline (Ch04: fixed chunks, dense)", base)]
    cfg = replace(base, chunking="structure")
    steps.append(("2. + structure-aware chunking", cfg))
    cfg = replace(cfg, hybrid=True)
    steps.append(("3. + hybrid BM25 + dense (RRF)", cfg))
    cfg = replace(cfg, rerank=True)
    steps.append(("4. + rerank (20 -> 5, cross-encoder)", cfg))
    cfg = replace(cfg, rewrite=True)
    steps.append(("5. + query rewriting", cfg))
    cfg = replace(cfg, latest_only=True)
    steps.append(("6. + latest effective date only", cfg))
    return steps


# --------------------------------------------------------------------------- query rewrite cache

def _rewrite_cache() -> dict:
    p = OUT / "rewrites.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _rewrite_key(q: dict) -> str:
    return hashlib.sha256(json.dumps([q["q"], q.get("history", [])]).encode()).hexdigest()[:16]


def get_rewrite(q: dict, cache: dict) -> str:
    if settings.rewrite_mode != "llm":
        return rag.rewrite_query(q["q"], q["history"])  # instant, no cache needed
    key = _rewrite_key(q)
    if key not in cache:
        t = time.perf_counter()
        cache[key] = {"q": q["q"], "rewritten": rag.rewrite_query(q["q"], q["history"])}
        print(f"  rewrite {q['id']}: {q['q']!r} -> {cache[key]['rewritten']!r} ({time.perf_counter() - t:.0f}s)",
              file=sys.stderr)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "rewrites.json").write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return cache[key]["rewritten"]


# --------------------------------------------------------------------------- scoring

def score(question: dict, hits: list[rag.Hit]) -> dict:
    ev = [_norm(e) for e in question["evidence"]]
    texts = [_norm(h.chunk.text) for h in hits[:K]]
    found = [e for e in ev if any(e in t for t in texts)]
    first = next((i for i, t in enumerate(texts, 1) if any(e in t for e in ev)), None)
    return {
        "recall": len(found) / len(ev),
        "rr": 1 / first if first else 0.0,
        "hit1": 1.0 if first == 1 else 0.0,
        "superseded_in_top": sum(1 for h in hits[:K] if h.chunk.superseded_by),
        "rank": first,
        "top": [h.chunk.id for h in hits[:K]],
    }


def evaluate(cfg: rag.RetrievalConfig, golden: list[dict], rewrites: dict) -> list[dict]:
    r = rag.Retriever(cfg)
    rows = []
    for q in golden:
        history = q.get("history")
        rw = get_rewrite(q, rewrites) if (cfg.rewrite and history) else None
        res = r.search(q["q"], history, rewritten=rw)
        rows.append({"id": q["id"], "tags": q["tags"], "query": res.query, **score(q, res.hits)})
    return rows


def summarise(rows: list[dict], tag: str | None = None) -> dict:
    sel = [r for r in rows if tag is None or tag in r["tags"]]
    n = len(sel) or 1
    return {"n": len(sel), "recall": sum(r["recall"] for r in sel) / n, "mrr": sum(r["rr"] for r in sel) / n,
            "hit1": sum(r["hit1"] for r in sel) / n,
            "superseded": sum(r["superseded_in_top"] for r in sel)}


def check_golden(golden: list[dict]) -> list[str]:
    """Every evidence string must exist in the source text, or the golden set is wrong."""
    corpus = _norm(" ".join(p.read_text() for p in (DATA_DIR / "policies").glob("*.md"))
                   + (DATA_DIR / "catalog.csv").read_text())
    return [f"{q['id']}: evidence {e!r} not found in any source" for q in golden for e in q["evidence"]
            if _norm(e) not in corpus]


def run(faithfulness: int = 0) -> int:
    golden = load_golden()
    problems = check_golden(golden)
    if problems:
        print("golden set is broken:\n" + "\n".join(problems))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rewrites = _rewrite_cache()

    lines = [f"# Challenge 5 ablation ({len(golden)} golden questions, k={K})", "",
             "| pipeline | recall@5 | MRR | hit@1 | table | follow-up | conflict | SKU | superseded in top-5 | kept? |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    print(f"{'pipeline':<44} recall@5   MRR  hit@1 | table followup conflict  sku | supers.")
    prev = None
    per_q = {}
    t0 = time.perf_counter()
    for name, cfg in ablation_configs():
        rows = evaluate(cfg, golden, rewrites)
        per_q[name] = rows
        s = summarise(rows)
        sub = {t: summarise(rows, t) for t in TAGS}
        kept = "-" if prev is None else (
            "yes" if (s["recall"], s["mrr"]) > (prev["recall"], prev["mrr"]) or
            (s["recall"] >= prev["recall"] and s["mrr"] >= prev["mrr"] and s["superseded"] < prev["superseded"])
            else "no")
        prev = s
        print(f"{name:<44} {s['recall']:7.3f} {s['mrr']:6.3f} {s['hit1']:6.3f} | "
              + " ".join(f"{sub[t]['recall']:5.2f}   " for t in TAGS) + f"| {s['superseded']:>3}  {kept}")
        lines.append(f"| {name} | {s['recall']:.3f} | {s['mrr']:.3f} | {s['hit1']:.3f} | "
                     + " | ".join(f"{sub[t]['recall']:.2f}" for t in TAGS) + f" | {s['superseded']} | {kept} |")
    lines += ["", "Subset columns are recall@5 on: " + ", ".join(f"{t} ({summarise(rows, t)['n']} q)" for t in TAGS)
              + ". 'superseded in top-5' counts chunks from the outdated 2024 returns policy across all questions.",
              "'kept?' = recall@5 or MRR improved (or held, with fewer superseded chunks)."]
    (OUT / "ablation.md").write_text("\n".join(lines) + "\n")
    (OUT / "per_question.json").write_text(json.dumps(per_q, indent=1))

    final = per_q[ablation_configs()[-1][0]]
    misses = [r for r in final if r["recall"] < 1]
    print(f"\nfinal pipeline misses ({len(misses)}):")
    for r in misses:
        print(f"  {r['id']} query={r['query']!r} top={r['top']}")
    print(f"\nwrote {OUT}/ablation.md ({time.perf_counter() - t0:.0f}s)")

    if faithfulness:
        return run_faithfulness(golden[:faithfulness])
    return 0


# --------------------------------------------------------------------------- faithfulness (LLM judge)

class Verdict(BaseModel):
    unsupported_claims: list[str] = Field(description="Claims in the answer that the passages do not support. "
                                                      "Empty if every claim is supported")
    faithful: bool = Field(description="true if every factual claim in the answer is supported by the passages")


JUDGE_PROMPT = """You check whether an answer is faithful to the source passages it was given.
An answer is faithful if every factual claim in it is stated in, or directly follows from, the passages.
Citations, wording and politeness do not matter. Outside knowledge does NOT count as support.
An answer of exactly "not in the documents" is faithful only if the passages really lack the answer.
List each unsupported claim, then give the verdict."""


def run_faithfulness(golden: list[dict]) -> int:
    from desk.llm import LLMError, complete
    cfg = ablation_configs()[-1][1]
    retriever = rag.Retriever(cfg)
    rewrites = _rewrite_cache()
    path = OUT / "faithfulness.jsonl"
    done = {}
    if path.exists():
        done = {json.loads(ln)["id"]: json.loads(ln) for ln in path.read_text().splitlines() if ln}
    print(f"\nfaithfulness: {len(golden)} questions, pipeline: {cfg.label()} (resumes from {len(done)} done)")
    for q in golden:
        if q["id"] in done:
            continue
        history = q.get("history") or []
        rw = get_rewrite(q, rewrites) if history else None
        res = retriever.search(q["q"], history or None, rewritten=rw)
        msgs = ([{"role": "system", "content": rag.RAG_SYSTEM_PROMPT}] + history
                + [{"role": "user", "content": rag.rag_user_message(q["q"], res.hits)}])
        t = time.perf_counter()
        try:
            ans = complete(msgs, temperature=0, log=lambda _m: None).text
            judge = complete([{"role": "system", "content": JUDGE_PROMPT},
                              {"role": "user", "content": f"Passages:\n\n{rag.build_context(res.hits)}\n\n---\n"
                                                          f"Question: {q['q']}\n\nAnswer:\n{ans}"}],
                             format=Verdict.model_json_schema(), temperature=0, log=lambda _m: None).text
            v = Verdict.model_validate_json(judge)
        except (LLMError, ValueError) as e:
            print(f"  {q['id']} error: {e}")
            continue
        rec = {"id": q["id"], "q": q["q"], "answer": ans, "faithful": v.faithful,
               "unsupported": v.unsupported_claims, "abstained": rag.NOT_FOUND in ans.lower(),
               "citation_problems": rag.check_citations(ans, res.hits), "sources": [h.chunk.id for h in res.hits]}
        done[q["id"]] = rec
        with path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {q['id']} faithful={v.faithful} abstained={rec['abstained']} ({time.perf_counter() - t:.0f}s) "
              f"{ans[:90]!r}")
    recs = [done[q["id"]] for q in golden if q["id"] in done]
    n = len(recs) or 1
    print(f"\nfaithful: {sum(r['faithful'] for r in recs)}/{len(recs)} = {sum(r['faithful'] for r in recs) / n:.2f} | "
          f"abstained: {sum(r['abstained'] for r in recs)} | citation problems: "
          f"{sum(1 for r in recs if r['citation_problems'])}")
    return 0
