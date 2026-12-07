"""Desk command-line entry point.

Commands: `desk doctor` (pre-setup), `desk ask` (Challenge 1), `desk chat` (Challenge 2),
`desk extract` and `desk accuracy` (Challenge 3), `desk ingest` and RAG in `desk ask` / `desk chat` (Challenge 4), `desk rag-eval` (Challenge 5).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

from desk.config import DATA_DIR, settings


def doctor() -> int:
    ok = True

    def check(label: str, passed: bool, hint: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"  [{'ok' if passed else 'FAIL'}] {label}" + (f"  -> {hint}" if hint and not passed else ""))

    print("Python")
    check(f"version {sys.version.split()[0]}", sys.version_info >= (3, 11), "use Python 3.11+")

    print("Ollama")
    try:
        with urllib.request.urlopen(f"{settings.ollama_host}/api/tags", timeout=5) as r:
            names = {m["name"] for m in json.load(r)["models"]}
        check(f"server reachable at {settings.ollama_host}", True)
        for m in (settings.model, settings.embed_model):
            present = m in names or f"{m}:latest" in names
            check(f"model {m} pulled", present, f"run: ollama pull {m}")
    except OSError:
        check(f"server reachable at {settings.ollama_host}", False, "start it: ollama serve (or open the Ollama app)")

    print("Seed data")
    check("data/catalog.csv", (DATA_DIR / "catalog.csv").exists(), "run: python scripts/generate_seed.py")
    db = DATA_DIR / "orders.db"
    if db.exists():
        n = sqlite3.connect(db).execute("select count(*) from orders").fetchone()[0]
        check(f"data/orders.db ({n} orders)", n > 0)
    else:
        check("data/orders.db", False, "run: python scripts/generate_seed.py")
    check(f"data/policies ({len(list((DATA_DIR / 'policies').glob('*.md')))} docs)",
          len(list((DATA_DIR / "policies").glob("*.md"))) >= 10)
    check(f"data/emails ({len(list((DATA_DIR / 'emails').glob('*.txt')))} emails)",
          len(list((DATA_DIR / "emails").glob("*.txt"))) >= 30)

    print("\nAll good." if ok else "\nFix the FAIL items above.")
    return 0 if ok else 1


def _footer(model: str | None, a) -> str:
    return (f"model: {model or settings.model} | tokens: {a.input_tokens} in / {a.output_tokens} out"
            f" | latency: {a.latency_s:.1f}s | cost: ₹{a.cost_inr:.4f}"
            + (f" | attempts: {a.attempts}" if a.attempts > 1 else ""))


def ask_cmd(question: str, model: str | None, temperature: float | None,
            no_rag: bool = False, debug: bool = False, k: int | None = None, naive: bool = False,
            off: dict | None = None) -> int:
    from desk.llm import LLMError, ask, complete
    log = lambda m: print(m, file=sys.stderr)

    if no_rag:  # Challenge 1 behaviour: the model alone
        try:
            a = ask(question, model=model, temperature=temperature, log=log)
        except LLMError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(a.text)
        print("\n" + "─" * 60)
        print(_footer(model, a))
        return 0

    from desk import rag
    cfg = rag.config_from_flags(naive=naive, k=k, **(off or {}))
    try:
        res = rag.Retriever(cfg).search(question)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    hits = res.hits
    if debug:
        print(f"pipeline: {cfg.label()}", file=sys.stderr)
        if res.dropped_superseded:
            print(f"dropped (superseded): {', '.join(res.dropped_superseded)}", file=sys.stderr)
        print(f"retrieved top {len(hits)}:\n{rag.format_hits(hits)}\n", file=sys.stderr)
    messages = [{"role": "system", "content": rag.RAG_SYSTEM_PROMPT},
                {"role": "user", "content": rag.rag_user_message(question, hits)}]
    try:
        a = complete(messages, model=model, temperature=0 if temperature is None else temperature,
                     log=log)  # long timeout: ~1,500 prompt tokens + qwen3 reasoning on CPU
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(a.text)
    note = rag.supersession_note(a.text, res)
    if note:
        print("\n" + note)
    print("\n" + "─" * 60)
    print("sources: " + ", ".join(f"{h.chunk.id} ({h.score:.2f})" for h in hits))
    for problem in rag.check_citations(a.text, hits):
        print(f"warning: {problem}")
    print(_footer(model, a))
    return 0


def ingest_cmd() -> int:
    from desk import rag
    try:
        for chunking in ("fixed", "structure"):
            s = rag.ingest(chunking, log=lambda m: print(m, file=sys.stderr))
            print(f"[{chunking}] {s['files']} files -> {s['chunks']} chunks "
                  f"(added {s['added']}, updated {s['updated']}, unchanged {s['unchanged']}, removed {s['removed']}); "
                  f"index holds {s['index_size']} vectors")
    except Exception as e:  # Ollama down, embed model missing...
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desk", description="Meridian Supply Co. customer-operations assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check environment, Ollama models and seed data")
    p_ask = sub.add_parser("ask", help="ask Desk a single question (no memory)")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", help=f"override DESK_MODEL (default {settings.model})")
    p_ask.add_argument("--temperature", type=float, help="sampling temperature, e.g. 0 or 1")
    p_ask.add_argument("--debug", action="store_true", help="print retrieved chunks and similarity scores")
    p_ask.add_argument("-k", type=int, help=f"chunks to retrieve (default {settings.top_k})")
    p_ask.add_argument("--no-rag", action="store_true", help="Challenge 1 behaviour: no retrieval")
    p_ask.add_argument("--naive", action="store_true", help="Challenge 4 retrieval (fixed chunks, dense only)")
    for step in ("hybrid", "rerank", "latest"):
        p_ask.add_argument(f"--no-{step}", action="store_true", help=f"switch off the {step} step")
    sub.add_parser("ingest", help="chunk, embed and index policies/ + catalog, both chunkings (idempotent)")
    p_ev = sub.add_parser("rag-eval", help="Ch05: retrieval ablation on the golden set (+ faithfulness)")
    p_ev.add_argument("--faithfulness", type=int, default=0, metavar="N",
                      help="also generate + judge answers for the first N golden questions (final pipeline)")
    p_chat = sub.add_parser("chat", help="interactive conversation with memory and streaming")
    p_chat.add_argument("--model", help=f"override DESK_MODEL (default {settings.model})")
    p_chat.add_argument("--temperature", type=float, help="sampling temperature")
    p_chat.add_argument("--show-thinking", action="store_true", help="print the model's reasoning (dimmed)")
    p_chat.add_argument("--load", metavar="NAME", help="start from a saved session")
    p_chat.add_argument("--no-rag", action="store_true", help="Challenge 2 behaviour: no retrieval")
    p_chat.add_argument("--debug", action="store_true", help="print retrieved chunks each turn")
    p_chat.add_argument("--naive", action="store_true", help="Challenge 4 retrieval (no query rewriting etc.)")
    p_ext = sub.add_parser("extract", help="extract OrderRequest JSON from the customer emails")
    p_ext.add_argument("emails", nargs="*", help="email numbers to run, e.g. 5 11 (default: all 30)")
    p_ext.add_argument("--model", help=f"override DESK_MODEL (default {settings.model})")
    p_ext.add_argument("--out", type=Path, help="output folder (default results/)")
    p_acc = sub.add_parser("accuracy", help="field-level accuracy of results against the hand labels")
    p_acc.add_argument("--results", type=Path, help="results folder (default results/)")
    p_acc.add_argument("-v", "--verbose", action="store_true", help="list every miss")
    p_srv = sub.add_parser("serve", help="web UI for everything up to Challenge 5")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn
        print(f"Desk UI on http://{args.host}:{args.port}")
        uvicorn.run("desk.web.app:app", host=args.host, port=args.port, log_level="warning")
        return 0

    if args.command == "extract":
        from desk.extract import run_batch
        return run_batch(args.emails or None, args.model, args.out)

    if args.command == "accuracy":
        from desk.evaluate import accuracy_report
        return accuracy_report(args.results, args.verbose)

    if args.command == "chat":
        from desk.chat import run_chat
        return run_chat(args.model, args.temperature, args.show_thinking, args.load,
                        rag=not args.no_rag, debug=args.debug, naive=args.naive)

    if args.command == "ask":
        return ask_cmd(args.question, args.model, args.temperature, args.no_rag, args.debug, args.k, args.naive,
                       {"no_hybrid": args.no_hybrid, "no_rerank": args.no_rerank, "no_latest_only": args.no_latest})

    if args.command == "rag-eval":
        from desk.rag_eval import run
        return run(args.faithfulness)

    if args.command == "ingest":
        return ingest_cmd()

    if args.command == "doctor":
        return doctor()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
