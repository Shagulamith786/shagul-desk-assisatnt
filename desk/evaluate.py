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


def accuracy_report(results_dir: Path | None = None, verbose: bool = False) -> int:
    results_dir = results_dir or settings.results_dir
    labels = {k: v for k, v in json.loads(LABELS_PATH.read_text()).items() if not k.startswith("_")}
    results, review = load_results(results_dir)
    if not results and not review:
        print(f"no results in {results_dir}/ - run: desk extract")
        return 1

    correct = Counter()
    misses: list[str] = []
    for eid, gold in sorted(labels.items()):
        g = _gold_values(gold)
        r = results.get(eid)
        p = _field_values(r["data"]) if r else None
        for f in FIELDS:
            if p is not None and _match(f, p[f], g[f]):
                correct[f] += 1
            else:
                why = "needs_review" if eid in review else ("no result" if p is None else f"got {p[f]!r}")
                misses.append(f"  {eid} {f:<22} want {g[f]!r}  {why}")

    n = len(labels)
    print(f"Field-level accuracy on {n} hand-labelled emails ({results_dir.name}/)")
    print("─" * 46)
    for f in FIELDS:
        print(f"{f:<24} {correct[f]:>3}/{n}  {correct[f] / n:6.1%}")
    total = sum(correct.values())
    print("─" * 46)
    print(f"{'overall':<24} {total:>3}/{n * len(FIELDS)}  {total / (n * len(FIELDS)):6.1%}")
    exact = sum(1 for eid in labels if not any(m.startswith(f"  {eid} ") for m in misses))
    print(f"{'emails fully correct':<24} {exact:>3}/{n}")

    _validity(results, review)
    _sku_check(results, load_catalog(), labels)
    if verbose and misses:
        print("\nMisses:")
        print("\n".join(misses))
    return 0


def _validity(results: dict, review: set) -> None:
    total = len(results) + len(review)
    repaired = sum(1 for r in results.values() if r["attempts"] > 1)
    print(f"\nValidity: {len(results)}/{total} valid ({repaired} after repair), "
          f"{len(review)} in needs_review, 0 unaccounted")
    if results:
        tin = sum(r["input_tokens"] for r in results.values())
        tout = sum(r["output_tokens"] for r in results.values())
        lat = sum(r["latency_s"] for r in results.values())
        print(f"Per email (valid): {tin / len(results):.0f} in / {tout / len(results):.0f} out tokens, "
              f"{lat / len(results):.0f}s")


def _sku_check(results: dict, catalog: dict[str, str], labels: dict) -> None:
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
                rows.append(f"  {eid} {sku:<12} DOES NOT EXIST   for {item['description']!r}")
            elif gold_skus is not None and sku not in gold_skus:
                wrong_real += 1
                rows.append(f"  {eid} {sku:<12} real but wrong   ({catalog[sku]}) for {item['description']!r}")
    print(f"\nSKU check (SKUs the model filled in from words, not copied from the email): {filled} filled, "
          f"{invented} do not exist in catalog.csv, {wrong_real} exist but are the wrong product (labelled emails)")
    if rows:
        print("\n".join(rows))
