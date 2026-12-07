# NOTES - Break it results

Record what actually happened for each challenge's Break it experiments: the command, the output (trimmed), and what it tells you.

## Pre-setup
- Model: `qwen3:4b` via Ollama (CPU only, Intel Mac with 16 GB RAM)
- Embeddings: `nomic-embed-text`

## Ch01 - One call

### Done when
- [x] General question answered ("What is a ball valve?", 47.0s, 95 in / 388 out tokens)
- [x] Usage footer on every call
- [x] Forced failure (`DESK_SIMULATE_429=1`): retried after 1s and 2s, then failed after 3 attempts with a clear message and exit code 1

### Break it
- [x] **"My name is Ravi" then "What is my name?"** (2026-12-03, qwen3:4b)
  - Call 1: "Hi Ravi! How can I assist you today?..." (32.1s)
  - Call 2: "I don't have access to your personal information or name..." (59.0s)
  - **Finding:** every call is stateless. The second request contains only the system prompt and "What is my name?", so the model has no way to know. Memory has to be something *we* send. Fixed in Ch02.
- [x] **Long question (multi-part procurement question, ~90 words)**
  - Blank terminal for **364 seconds**, then: `error: gave up after 3 attempts: timed out after 120s`
  - **Finding 1:** the user sees nothing until the full answer is ready. On CPU at about 8 tokens/s, a long answer takes longer than the timeout, so the user gets no answer at all. Streaming (Ch02) shows tokens as they arrive.
  - **Finding 2:** retrying a timeout caused by slow generation only wastes time: each retry restarts the same 120s+ generation. Retry fits transient errors (429, connection drop), not "the answer is long".
- [x] **"What is Meridian's return window for opened items?"** (run 2026-12-07, after Ch03)
  - Reply: *"Meridian's policy states that **opened items are non-returnable**..."*, plus a made-up support address (`support@meridian.co.in`) and phone number
  - Truth (`returns-policy-2025.md`): opened items **are** returnable within 30 days if unused, 45 days for gold-tier customers, with a 10% restocking fee
  - **Finding:** it stated the opposite of the real policy, with confidence and with invented contact details. The model has never seen our documents. Ch04 (RAG) addresses this.

### Other observations
- `think=False` does not stop qwen3:4b from reasoning. Output tokens (280-483) are far more than the visible answer needs, which explains much of the latency. The reasoning is stripped in `_strip_thinking`. Try `llama3.1:8b` for comparison.

## Ch02 - Conversation

### Done when
- [x] Memory: "My name is Ravi" → "What is my name?" → "Ravi" (the Ch01 failure is fixed)
- [x] Follow-up: "Name three types of industrial valves" → "What is the second one used for?" → answered about ball valves (the 2nd in its list)
- [x] Streams token by token; shows "thinking... (N chars)" while qwen3 reasons
- [x] `/save test-ravi`, quit, new run, `/load test-ravi` → still remembered "Ravi"
- Tokens per turn + running total shown. History sent grew 2 → 4 → 6 → 8 → 10 messages

### Break it
- [x] **Five emails (01, 05, 06, 11, 14) → "List the order lines", three fresh runs, `json.loads()` each**
  - All 3 runs: `json.loads: FAILED (Expecting value at char 0)`, because the output is markdown prose with a preamble and a footnote
  - Format drift between runs: numbered list (runs 1, 3) vs bullets (run 2); `SKU x 40` (runs 1, 3) vs `30 x item` (run 2)
  - Content drift: email-11's pump quote was `x 3` in runs 1 and 3 but "No new order lines" in run 2
  - Quantities in words stayed as words: the email says "a couple of the 1 HP gear pumps"; the runs gave "a few" (wrong), "A few" and "couple"
  - Products described in words got no SKU ("2-inch brass valve", which matches 2 SKUs in the catalog). The 20 L degreaser, which doesn't exist in the catalog, was passed through without comment
  - Slow: 150-216s per run, 986-1173 output tokens
  - **Finding:** prose is fine for a human, useless for code. No stable field names, no stable format, no guarantee it parses. Ch03 needs schema-enforced output plus validation.
- [x] **40 turns, then ask about turn 2** (parked for Ch09)
  - Turn 1: "Hi, I'm Ravi". Turn 2: "PO reference is PO-7781-KX". Turns 3-39: one-sentence product questions. Turn 40: "What PO reference did I give you?"
  - **Default window (3,000 tokens): it remembered** ("PO-7781-KX"). Short turns kept the whole history at about 1,785 tokens, so the window never slid.
  - What did break: cost and speed grow with every turn, because the full history is resent each time
    | turn | input tokens | first word |
    |---|---|---|
    | 1 | 197 | 30s |
    | 20 | 991 | - |
    | 39 | 1,732 | 151s |
    Session total after 40 turns: **57,118 tokens**.
  - **Rerun with a small window (`DESK_HISTORY_TOKENS=400`, 10 turns):** the window started dropping at turn 6
    - "What PO reference did I give you?" → *"I don't have access to any purchase order references from this chat. **No PO number was provided** at the start of our conversation."* Turn 2 was dropped, so the model **forgot it and then stated something false with confidence**, instead of saying it may have lost earlier context.
    - "What is my name?" → "Ravi". Turn 1 was **pinned** (stretch goal), so it survived.
  - **Finding:** a sliding window forgets silently, and the model can't tell "never said" from "dropped". Resending everything is no better: it gets slower and more expensive every turn. Ch09 (compaction, memory) addresses both.

## Ch03 - Structured outputs

Commands: `desk extract` (all 30 emails), then `desk accuracy -v`. Model qwen3:4b, temperature 0, Ollama `format=<JSON schema>`.

### Design
- Schema: [desk/schema.py](desk/schema.py). JSON-schema mode constrains decoding; Pydantic validators also check SKU format `MS-ABC-0000`, order ID format `MS-12345`, quantity > 0, confidence 0-1, and the cross-field rules.
- **Multi-intent rule:** `intent` is the intent of the *first* request in reading order. `other_intents` holds the remaining distinct intents in order, never repeating `intent`. `line_items` holds only products to buy, quote or add, so it is allowed only if `order` is among the intents. Cancellations, payment terms and document requests are `other`.
- Repair: on a validation failure, the errors go back to the model as a new user message, up to 2 times. Anything still failing goes to `results/needs_review.jsonl`.
- Labels: 15 emails in `data/labels/extraction-labels.json` (01, 02, 03, 05, 06, 07, 08, 09, 10, 11, 14, 18, 22, 25, 27). `any_of` is used where two readings are defensible.

### Done when
- [x] **100% accounted for:** 27/30 valid (21 on the first try, 6 after repair), 3 in needs_review (emails 11, 15, 27), 0 unparsed
- [x] Accuracy report with one command: `desk accuracy`
- [x] Multi-intent handled by an explicit, validated rule (above). Email-05 → `order + [status, other]`, email-08 → `status + [return]`, email-30 → `order + [status, complaint]`
- Cost: 29,083 in / 8,888 out tokens for 30 emails, 1,371s wall time (46s per email, CPU only)

### Field-level accuracy (15 labelled emails, needs_review counts as wrong)
| field | correct | accuracy |
|---|---|---|
| company | 13/15 | 86.7% |
| intent | 12/15 | 80.0% |
| other_intents | 12/15 | 80.0% |
| order_ids | 12/15 | 80.0% |
| requested_date | 12/15 | 80.0% |
| urgency | 5/15 | 33.3% |
| line_items.count | 13/15 | 86.7% |
| line_items.skus | 7/15 | 46.7% |
| line_items.quantities | 13/15 | 86.7% |
| **overall** | **99/135** | **73.3%** |

Emails fully correct: 2/15. "A couple of the 1 HP gear pumps" → 2 and "about two hundred" → 200 now come out as numbers (they stayed as words in Ch02).

### What the repair loop caught (15 repair prompts in total)
- Product words in the SKU field: `'2-inch brass valve'`, `'63A cable gland sets'`, `'4-inch bench vise'`
- Garbled order IDs: `MS-1042:22`, `MS-1:0272`
- An order ID in the SKU field: `MS-10322`
- **After being told the format, the model made up SKUs that fit it:** `MS-63A-0000`, `MS-M10-0001`. The repair made the value valid, not true.
- Intent rule broken: `other_intents` repeated the primary intent; `line_items` present with no `order` intent
- Emails 11 (4 intents), 15 and 27 still failed after 2 repairs → needs_review. The longest, messiest emails are the ones that fail.

### Other observations
- **Urgency is the weakest field (33%):** the model marks almost everything `high`; a routine order (email-01) and a plain status question (email-02) both came out high. The rule in the field description is not enough for a 4B model, or my labels are stricter than the rule. Either way, an enum without a calibrated rule gives you valid but useless values.
- **Placeholders from the schema leak into the data:** email-05 got `order_ids: ["MS-12345"]`, the example written in my field description. Format examples in descriptions become values.
- Email-06 `requested_date: 2026-11-26` is the email's *sent* date, not a delivery date.

### Break it
- [x] **Invented SKUs for products described in words**
  - Of the SKUs the model filled in itself (not copied from the email): **4 filled, 4 do not exist in catalog.csv (100%)**
    - email-05: `MS-ABC-0001` for "2-inch brass valve", `MS-ABC-0002` for "1 HP gear pumps"
    - email-30: `MS-ABC-0001` for "1-inch PVC valves", `MS-ABC-0002` for "stainless"
  - The model copied `MS-ABC-0000` from my schema description and counted up. Each SKU passes the regex, so validation accepts it.
  - Two more made-up SKUs (`MS-63A-0000`, `MS-M10-0001`) were caught only because they broke the format. A plausible-looking fake such as `MS-PMP-0125` would have gone straight through.
  - Elsewhere the model mostly gave up: `line_items.skus` is right in only 7/15. It returned null even for unambiguous products (63A MCB = `MS-ELC-0150`, 5-inch angle grinder = `MS-TLS-0190`), because it has never seen the catalog.
  - **Finding:** structured output guarantees the *shape*, not the *truth*. The schema can check that a SKU looks like a SKU, but only the catalog can say whether it exists. The model needs our data at question time. Ch04 provides it.
- [x] **Policy question in chat:** "A customer opened a bench vise but never used it. Can they return it, within how many days, and is there a restocking fee?"
  - Reply opens with *"I don't have access to Meridian's specific return policies"*, then: *"most distributors allow **14–30 days** from delivery for unused items"*, "must be unused/**unopened**", "They'll check your return eligibility **within 24 hours**", and ends with *"(Note: I won't guess policy terms)"*, straight after guessing them
  - Truth: 30 days for opened-but-unused items (45 for gold tier), 10% restocking fee (`returns-policy-2025.md`, effective 2025-10-01)
  - No source, no citation, and a fabricated turnaround time. The Ch02 "say you don't know" rule makes it hedge, but it still guesses. With the plain `desk ask` prompt it was worse: "opened items are non-returnable" (see Ch01).
  - **Finding:** the model cannot answer policy questions, because the policies are not in its context. It needs retrieval plus citations so that each claim can be checked → Ch04.

## Ch04 - Naive RAG
- [ ] Exact SKU search `MS-VLV-0200`
- [ ] Answer that lives in a table
- [ ] Contradicting policies
- [ ] "what about for bulk?"
- [ ] Retrieval quality as a number?

## Ch05 - Advanced RAG
- [ ] "Where is order MS-10422 right now?"
- [ ] 12% bulk discount on 340 units at ₹1,875 (correct answer: ₹5,61,000)
- [ ] "Cancel that order."

## Ch06 - Tool calling
- [ ] Apex delayed-orders task

## Ch07 - Agent loop
- [ ] Sharing tools with a teammate's IDE
- [ ] Lines of glue for a third-party API
- [ ] 5 agents x 10 systems

## Ch08 - MCP
## Ch09 - Context and memory
## Ch10 - Harness
## Ch11 - Durable workflows
## Ch12 - Multi-agent
## Ch13 - Evals
## Ch14 - Security
## Ch15 - Production
