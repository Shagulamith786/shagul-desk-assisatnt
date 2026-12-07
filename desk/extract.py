"""Challenge 3: turn customer emails into validated OrderRequest records.

Per email: constrained JSON call -> Pydantic validation -> on failure, send the validation errors
back and ask for a corrected object (max `settings.max_repairs` times) -> still failing goes to
needs_review. Every email ends up in exactly one of results.jsonl (valid) or needs_review.jsonl.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from desk.config import DATA_DIR, settings
from desk.llm import LLMError, chat_json
from desk.schema import OrderRequest

EXTRACT_SYSTEM_PROMPT = """You extract structured data from customer emails sent to Meridian Supply Co., \
a B2B distributor of industrial supplies in India. Return ONE JSON object matching the schema. No prose.

Rules:
- intent is the intent of the FIRST request in the email. Put every other distinct intent in \
other_intents, in reading order. Never repeat intent inside other_intents.
- Intent meanings: order = buy, ask for a quote or price, or add items to an order. \
status = where is an order, when will it ship or arrive. complaint = delay, wrong or damaged or \
faulty goods, poor service. return = send goods back, or credit/refund for goods already returned. \
other = cancellations, payment or credit terms, documents (warranty, SDS, catalogue), product questions.
- line_items: ONLY products the customer wants to buy, quote, or add to an order. Do not list \
products that are only mentioned in a status question, complaint or return. If no intent is \
'order', line_items must be [].
- sku: copy it if the email gives it. Otherwise fill it only if you can identify the exact Meridian \
product; else null. Always fill description with the customer's own words for the product.
- quantity is a number: "a couple" = 2, "two hundred" = 200, "fifty pairs" = 50. Null if not given.
- requested_date: the date the goods are needed by, as YYYY-MM-DD, resolved against the email's \
Date: header (same year unless the month has already passed). Null if no delivery date is given.
- order_ids: every existing order ID mentioned, format MS-12345.
- customer.company: from the signature, or from the email domain if there is no signature."""

REPAIR_PROMPT = """Your JSON failed validation:
{errors}
Return the corrected JSON object only, following the rules and the schema."""

SCHEMA = OrderRequest.model_json_schema()


@dataclass
class Extraction:
    email_id: str
    data: OrderRequest | None
    raw: str
    attempts: int = 0                      # model calls made (1 + repairs)
    errors: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.data is not None


def _format_errors(e: ValidationError | json.JSONDecodeError) -> str:
    if isinstance(e, json.JSONDecodeError):
        return f"- not valid JSON: {e}"
    return "\n".join(f"- {'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
                     for err in e.errors())


def extract_email(email_id: str, text: str, model: str | None = None, log=print) -> Extraction:
    messages = [{"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                {"role": "user", "content": text}]
    result = Extraction(email_id=email_id, data=None, raw="")
    start = time.perf_counter()

    for attempt in range(1, settings.max_repairs + 2):
        result.attempts = attempt
        try:
            a = chat_json(messages, SCHEMA, model=model, log=log)
        except LLMError as e:
            result.errors.append(f"model call failed: {e}")
            break
        result.input_tokens += a.input_tokens
        result.output_tokens += a.output_tokens
        result.raw = a.text
        try:
            result.data = OrderRequest.model_validate_json(a.text)
            break
        except ValidationError as e:
            err = _format_errors(e)
        except json.JSONDecodeError as e:  # model_validate_json raises ValidationError, kept for safety
            err = _format_errors(e)
        result.errors.append(err)
        if attempt <= settings.max_repairs:
            log(f"  [repair {attempt}/{settings.max_repairs}] {err.splitlines()[0]}")
            messages += [{"role": "assistant", "content": a.text},
                         {"role": "user", "content": REPAIR_PROMPT.format(errors=err)}]

    result.latency_s = time.perf_counter() - start
    return result


def load_emails(only: list[str] | None = None) -> list[tuple[str, str]]:
    paths = sorted((DATA_DIR / "emails").glob("email-*.txt"))
    emails = [(p.stem, p.read_text()) for p in paths]
    if only:
        wanted = {f"email-{int(x):02d}" if x.isdigit() else x for x in only}
        emails = [e for e in emails if e[0] in wanted]
    return emails


def run_batch(only: list[str] | None = None, model: str | None = None,
              out_dir: Path | None = None) -> int:
    out_dir = out_dir or settings.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path, review_path = out_dir / "results.jsonl", out_dir / "needs_review.jsonl"
    model = model or settings.model
    emails = load_emails(only)
    if not emails:
        print("no emails matched", file=sys.stderr)
        return 1

    # Selected emails are re-run; everything else already in the files is kept.
    def keep(path: Path) -> list[str]:
        if not path.exists():
            return []
        ids = {e[0] for e in emails}
        return [ln for ln in path.read_text().splitlines() if ln and json.loads(ln)["email_id"] not in ids]

    kept_ok, kept_review = keep(results_path), keep(review_path)
    new_ok, new_review = [], []
    tot_in = tot_out = 0
    t0 = time.perf_counter()
    log = lambda m: print(m, file=sys.stderr)

    print(f"Extracting {len(emails)} emails with {model} -> {out_dir}/")
    for i, (eid, text) in enumerate(emails, 1):
        r = extract_email(eid, text, model=model, log=log)
        tot_in += r.input_tokens
        tot_out += r.output_tokens
        base = {"email_id": eid, "model": model, "attempts": r.attempts,
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                "latency_s": round(r.latency_s, 1)}
        if r.ok:
            new_ok.append(json.dumps({**base, "data": r.data.model_dump(mode="json")}))
            d = r.data
            print(f"[{i:2}/{len(emails)}] {eid} ok   {d.intent.value:<9} +{[x.value for x in d.other_intents]}"
                  f" items={len(d.line_items)} attempts={r.attempts} {r.latency_s:.0f}s")
        else:
            new_review.append(json.dumps({**base, "errors": r.errors, "raw": r.raw}))
            print(f"[{i:2}/{len(emails)}] {eid} NEEDS_REVIEW after {r.attempts} attempts {r.latency_s:.0f}s")
        # write after every email, so a long batch that dies keeps its progress
        results_path.write_text("".join(ln + "\n" for ln in sorted(kept_ok + new_ok, key=_eid)))
        review_path.write_text("".join(ln + "\n" for ln in sorted(kept_review + new_review, key=_eid)))

    n = len(emails)
    repaired = sum(1 for ln in new_ok if json.loads(ln)["attempts"] > 1)
    print("\n" + "─" * 60)
    print(f"valid: {len(new_ok)}/{n} (of which repaired: {repaired}) | needs_review: {len(new_review)}/{n}")
    print(f"tokens: {tot_in} in / {tot_out} out | wall time: {time.perf_counter() - t0:.0f}s"
          f" | avg {(time.perf_counter() - t0) / n:.0f}s per email")
    return 0


def _eid(line: str) -> str:
    return json.loads(line)["email_id"]
