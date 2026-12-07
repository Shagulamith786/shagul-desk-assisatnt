"""Challenge 3: field-level accuracy against hand labels, plus a SKU reality check.

`desk accuracy` reads results/results.jsonl (+ needs_review.jsonl) and data/labels/extraction-labels.json.
An email that landed in needs_review, or has no result, counts as wrong on every field.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from desk.config import DATA_DIR, settings

LABELS_PATH = DATA_DIR / "labels" / "extraction-labels.json"
FIELDS = ["company", "intent", "other_intents", "order_ids", "requested_date", "urgency",
          "line_items.count", "line_items.skus", "line_items.quantities"]


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _options(gold):
    return gold["any_of"] if isinstance(gold, dict) and "any_of" in gold else [gold]


def _field_values(d: dict) -> dict:
    items = d.get("line_items", [])
    return {
        "company": d.get("customer", {}).get("company"),
        "intent": d.get("intent"),
        "other_intents": d.get("other_intents", []),
        "order_ids": d.get("order_ids", []),
        "requested_date": d.get("requested_date"),
        "urgency": d.get("urgency"),
        "line_items.count": len(items),
        "line_items.skus": [i.get("sku") for i in items],
        "line_items.quantities": [i.get("quantity") for i in items],
    }


def _gold_values(g: dict) -> dict:
    items = g["line_items"]
    return {**{k: g[k] for k in ("company", "intent", "other_intents", "order_ids", "requested_date", "urgency")},
            "line_items.count": len(items),
            "line_items.skus": [i["sku"] for i in items],
            "line_items.quantities": [i["quantity"] for i in items]}


def _match(fieldname: str, pred, gold) -> bool:
    for g in _options(gold):
        if fieldname == "company":
            p, gg = _norm(pred), _norm(g)
            ok = bool(p) and (gg in p or p in gg)
        elif fieldname in ("other_intents", "order_ids"):
            ok = set(pred) == set(g)
        elif fieldname in ("line_items.skus", "line_items.quantities"):
            key = lambda x: "null" if x is None else str(float(x) if isinstance(x, (int, float)) else x)
            ok = Counter(map(key, pred)) == Counter(map(key, g))
        else:
            ok = pred == g
        if ok:
            return True
    return False


def load_results(results_dir: Path) -> tuple[dict, set]:
    ok, review = {}, set()
    for name, target in (("results.jsonl", ok), ("needs_review.jsonl", None)):
        path = results_dir / name
        if not path.exists():
            continue
        for ln in path.read_text().splitlines():
            if not ln:
                continue
            r = json.loads(ln)
            if target is None:
                review.add(r["email_id"])
            else:
                target[r["email_id"]] = r
    return ok, review


def load_catalog() -> dict[str, str]:
    with open(DATA_DIR / "catalog.csv", newline="") as f:
        return {row["sku"]: row["name"] for row in csv.DictReader(f)}


def accuracy_data(results_dir: Path | None = None) -> dict | None:
    """Everything the accuracy report shows, as data (used by the CLI and the web UI)."""
    results_dir = results_dir or settings.results_dir
    labels = {k: v for k, v in json.loads(LABELS_PATH.read_text()).items() if not k.startswith("_")}
    results, review = load_results(results_dir)
    if not results and not review:
        return None

    correct = Counter()
    misses: list[dict] = []
    for eid, gold in sorted(labels.items()):
        g = _gold_values(gold)
        r = results.get(eid)
        p = _field_values(r["data"]) if r else None
        for f in FIELDS:
            if p is not None and _match(f, p[f], g[f]):
                correct[f] += 1
            else:
                why = "needs_review" if eid in review else ("no result" if p is None else f"got {p[f]!r}")
                misses.append({"email": eid, "field": f, "want": g[f], "why": why})

    n = len(labels)
    missed = {m["email"] for m in misses}
    tin = sum(r["input_tokens"] for r in results.values())
    tout = sum(r["output_tokens"] for r in results.values())
    lat = sum(r["latency_s"] for r in results.values())
    return {
        "results_dir": results_dir.name,
        "n": n,
        "fields": [{"field": f, "correct": correct[f], "accuracy": correct[f] / n} for f in FIELDS],
        "overall": {"correct": sum(correct.values()), "total": n * len(FIELDS),
                    "accuracy": sum(correct.values()) / (n * len(FIELDS))},
        "fully_correct": sum(1 for eid in labels if eid not in missed),
        "misses": misses,
        "validity": {"valid": len(results), "total": len(results) + len(review),
                     "repaired": sum(1 for r in results.values() if r["attempts"] > 1),
                     "needs_review": sorted(review)},
        "per_email": ({"input_tokens": tin / len(results), "output_tokens": tout / len(results),
                       "latency_s": lat / len(results)} if results else None),
        "sku_check": _sku_check(results, load_catalog(), labels),
    }


def accuracy_report(results_dir: Path | None = None, verbose: bool = False) -> int:
    d = accuracy_data(results_dir)
    if d is None:
        print(f"no results in {(results_dir or settings.results_dir)}/ - run: desk extract")
        return 1
    n = d["n"]
    print(f"Field-level accuracy on {n} hand-labelled emails ({d['results_dir']}/)")
    print("─" * 46)
    for f in d["fields"]:
        print(f"{f['field']:<24} {f['correct']:>3}/{n}  {f['accuracy']:6.1%}")
    print("─" * 46)
    o = d["overall"]
    print(f"{'overall':<24} {o['correct']:>3}/{o['total']}  {o['accuracy']:6.1%}")
    print(f"{'emails fully correct':<24} {d['fully_correct']:>3}/{n}")

    v = d["validity"]
    print(f"\nValidity: {v['valid']}/{v['total']} valid ({v['repaired']} after repair), "
          f"{len(v['needs_review'])} in needs_review, 0 unaccounted")
    if d["per_email"]:
        pe = d["per_email"]
        print(f"Per email (valid): {pe['input_tokens']:.0f} in / {pe['output_tokens']:.0f} out tokens, "
              f"{pe['latency_s']:.0f}s")
    sc = d["sku_check"]
    print(f"\nSKU check (SKUs the model filled in from words, not copied from the email): {sc['filled']} filled, "
          f"{sc['invented']} do not exist in catalog.csv, {sc['wrong_real']} exist but are the wrong product "
          f"(labelled emails)")
    for r in sc["rows"]:
        print(f"  {r['email']} {r['sku']:<12} {r['problem']:<16} for {r['description']!r}")
    if verbose and d["misses"]:
        print("\nMisses:")
        for m in d["misses"]:
            print(f"  {m['email']} {m['field']:<22} want {m['want']!r}  {m['why']}")
    return 0


def _sku_check(results: dict, catalog: dict[str, str], labels: dict) -> dict:
    """Break it: of the SKUs the model filled in itself (not copied from the email), how many exist?"""
    from desk.extract import load_emails
    texts = dict(load_emails())
    filled = invented = wrong_real = 0
    rows = []
    for eid, r in sorted(results.items()):
        gold_skus = {i["sku"] for i in labels.get(eid, {}).get("line_items", [])} if eid in labels else None
        for item in r["data"]["line_items"]:
            sku = item.get("sku")
            if not sku or sku in texts.get(eid, ""):
                continue  # null, or copied verbatim from the email
            filled += 1
            if sku not in catalog:
                invented += 1
                rows.append({"email": eid, "sku": sku, "problem": "DOES NOT EXIST", "description": item["description"]})
            elif gold_skus is not None and sku not in gold_skus:
                wrong_real += 1
                rows.append({"email": eid, "sku": sku, "problem": f"real but wrong ({catalog[sku]})",
                             "description": item["description"]})
    return {"filled": filled, "invented": invented, "wrong_real": wrong_real, "rows": rows}
