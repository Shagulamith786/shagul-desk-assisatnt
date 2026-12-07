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

Commands: `desk ingest`, then `desk ask [--debug] "..."` and `desk chat [--debug]`. Embeddings: nomic-embed-text (with `search_document:` / `search_query:` prefixes). Store: **FAISS** `IndexFlatIP` over L2-normalised vectors (cosine similarity) in `vectorstore/`. Chroma would not install on this Intel Mac: its `bcrypt` dependency failed to build.

### Design
- Chunking: fixed size, about 500 tokens (2,000 characters at ~4 characters per token) with 50 tokens of overlap, snapped to whitespace. Nothing else is respected: no headings, tables or sections.
- Chunk ID `<file>#<n>` (1-based) doubles as the citation: `[warranty.md#1]`.
- Idempotent ingest: the index is rebuilt from the current files on every run, so a chunk ID can't appear twice. Embeddings are cached by content hash.
- Answer prompt: answer ONLY from the passages, cite every factual sentence, otherwise reply exactly `not in the documents`. Temperature 0.
- After every answer, `check_citations` warns if there is no citation or a citation points to a chunk that wasn't retrieved.
- Chat: retrieval runs on each user message exactly as typed. The passages go only into the copy sent to the model; the saved history keeps the plain question.

### Done when
- [x] **Policy questions answered with correct citations**
  - "Warranty period for pumps?" → "18 months [warranty.md#1]" ✓ (warranty table: Pumps | 18 months)
  - "Courier for hazardous goods, can they go by air?" → "Safexpress and Gati... cannot be shipped by air [hazardous-goods.md#1]" ✓
  - "Discount for 340 units, approval?" → "8%, no approval [bulk-pricing.md#1]" ✓
  - "Longest transit time?" → "Gati, 6 business days [shipping-and-delivery.md#1]" ✓
- [x] **Out of scope → `not in the documents`:** "capital of France" (top score 0.47) and "free lunch for visiting customers" (0.64)
- [x] **Idempotent ingest:** 1st run added 13 chunks; 2nd run 0 added / 13 unchanged, index still 13 vectors. Editing `warranty.md` gave 1 updated, 12 unchanged, still 13 vectors (no duplicate).
- [x] Stretch: `--debug` prints the retrieved chunks with similarity scores

### Observations
- **500-token chunks ≈ whole documents here.** The 12 policies are 0.9–2 KB each, so they became 13 chunks: 11 documents fit in one chunk, and `shipping-and-delivery.md` split into #1 plus a 230-character tail #2 (sections 4.4–5.1). Citations like `[returns.md#3]` never occur, and top-4 already returns 31% of everything indexed.
- **Slow:** every question carries ~1,300–1,700 prompt tokens. Answers took 65–250s; qwen3 still writes 400–1,800 hidden reasoning tokens with `think=False`. The default 120s timeout failed, so RAG calls now use 300s. One call needed a retry and took 592s in total.
- The hazmat answer was right, but `hazardous-goods.md` ranked only **4th** (0.676), behind shipping, damaged-goods and the 2024 returns policy. With top-3 it would have been missed.
- Bug found and fixed: the retry message always said "timed out after 120s", whatever timeout was in use.

### Break it
- [x] **Exact SKU `MS-VLV-0200`**
  - The top hits are `customer-communication.md` (0.53), `data-privacy.md`, `damaged-goods-claims.md`, `warranty.md`, i.e. unrelated documents with almost identical scores. Embeddings carry no meaning for an ID string.
  - Answer: "not in the documents" (correct: the catalog isn't indexed). "Price and stock of MS-VLV-0200?" also gave "not in the documents".
  - **Finding:** dense retrieval can't do exact identifier lookup, and nothing indexes the catalog. Needs keyword (BM25) search and a catalog index → Ch05.
- [x] **Answer in a table**
  - With the default chunks, tables were *not* cut, because each document fits in one chunk. "340 units" → 8%, no approval ✓; "longest transit" → Gati ✓.
  - Rerun with `DESK_CHUNK_TOKENS=100` (47 chunks): the bulk-pricing table was **split mid-row** (`| 100 - 249 | 5% |` ends chunk #1). Chunk #2 starts with `- 99 | 3% | None |` and has **lost the header row** (`Quantity per line | Discount | Approval needed`) as well as the document title and effective date. "600 units?" → "12%, Sales manager [bulk-pricing.md#2]" was still right, but only because both halves ranked in the top 2 (0.735 / 0.733).
  - **Finding:** fixed-size chunking ignores structure. Whether a table stays whole depends on document length, not design. Needs structure-aware chunking that keeps tables whole and adds a context header to each chunk → Ch05.
- [x] **Contradicting policies** (2024: opened items 15 days, 15% fee; 2025: 30 days, 10% fee)
  - `desk ask "What is the return window and restocking fee for opened items?"` gave 2025 #1 (0.735) and 2024 #2 (0.733), and the answer was "30 days, 10% [returns-policy-2025.md#1]". Right, but a margin of **0.002**, and it never mentioned the conflict.
  - Chat: "How long do I have to return an opened item?" gave **2024 #1 (0.732)** and 2025 #2 (0.710), and the answer was **"You have 15 days... [returns-policy-2024.md#1]"**: wrong, from the outdated policy, and properly cited. The citation makes the wrong answer *look* more trustworthy.
  - **Finding:** retrieval has no notion of effective dates or superseded documents; which policy wins depends on how the question is worded. Needs metadata (effective date) filtering, and the answer must say which document it used and why → Ch05.
- [x] **Vague follow-up in chat: "what about for bulk?"** (after the returns question)
  - Retrieved for the literal text `'what about for bulk?'`: bulk-pricing #1 (0.70), shipping #1, shipping #2, refunds. **Neither returns policy was retrieved**, so the conversation topic was lost.
  - Answer: "not in the documents". As it happens, that is correct (neither returns policy mentions bulk), but only by luck: the search never looked at the returns policies. Had there been a bulk-returns clause, it would have been missed.
  - **Finding:** the follow-up is embedded without the chat history, so the search query means nothing on its own. Needs query rewriting (history + follow-up → standalone query) → Ch05.
- [x] **How good is retrieval, as a number?**
  - Honest answer before this experiment: **unknown**. Nothing measured it.
  - Quick spot check (`python scripts/ch04_retrieval_spotcheck.py`, 14 hand-written questions, document level): **hit@1 0.71, hit@4 1.00, MRR@4 0.86**
  - hit@4 = 1.00 means little: top-4 of 13 chunks is almost a third of everything indexed. The misses at rank 1 are telling: "return an opened item" → 2024 policy; "new customer pay 30 days after delivery" → shipping; "cancel after shipped" → shipping; "share order history" → customer-communication.
  - **Finding:** 14 questions written by the same person who built the system is a smoke test, not a metric. Ch05 needs a proper golden set mapped to chunks, plus recall@5 and MRR, and a re-measure after every change.

## Ch05 - Advanced RAG, measured

Commands: `desk ingest` (builds the `fixed` and `structure` indexes), then `desk rag-eval`. Results in `results/ch05/ablation.md` and `per_question.json`.

### Golden set
`data/labels/rag-golden.json`: 40 questions (10 table, 6 follow-up with chat history, 3 conflicting-policy, 4 exact-SKU). A chunk counts as relevant if it contains the question's **evidence text**, not a chunk ID, so the same set scores both chunking strategies. Conflict questions accept only the 2025 policy's text. `rag-eval` first checks that every evidence string exists in the sources.

### What each step does
- **Structure-aware chunking:** split on `##` headings; tables are never split; every chunk gets a header (document, doc_id, effective date, *Supersedes: …* / *SUPERSEDED BY …*). One chunk per catalog row. Result: 53 policy sections + 200 products = 253 chunks.
- **Hybrid:** my own BM25 (k1 1.5, b 0.75; tokenizer keeps `ms-vlv-0200` whole *and* splits it) + dense, merged with reciprocal rank fusion (k = 60).
- **Rerank:** FlashRank `ms-marco-MiniLM-L-12-v2` cross-encoder (ONNX, ~5 ms); 20 candidates → 5.
- **Query rewriting:** follow-up + history → standalone query. Default `DESK_REWRITE=concat` prepends the previous user question; `DESK_REWRITE=llm` asks the model (see below).
- **Metadata filter:** documents in the same family (doc_id without the year: POL-RET) with an older effective date are superseded and dropped. The answer prompt says to follow the latest effective date and say so.

### Ablation (40 questions, k = 5, cumulative)
| pipeline | recall@5 | MRR | hit@1 | table | follow-up | conflict | SKU | superseded chunks in top-5 | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 1. baseline (Ch04: fixed chunks, dense) | 0.900 | 0.751 | 0.650 | 1.00 | 0.83 | 1.00 | 0.50 | 27 | - |
| 2. + structure-aware chunking | 0.800 | 0.695 | 0.625 | 0.75 | 0.17 | 0.67 | 0.75 | 15 | no* |
| 3. + hybrid BM25 + dense (RRF) | 0.875 | 0.826 | 0.800 | 0.75 | 0.50 | 1.00 | 1.00 | 14 | yes |
| 4. + rerank (20 → 5) | 0.900 | 0.846 | 0.800 | 0.83 | 0.50 | 1.00 | 1.00 | 11 | yes |
| 5. + query rewriting | 0.975 | 0.950 | 0.925 | 1.00 | 1.00 | 1.00 | 1.00 | 13 | yes |
| 6. + latest effective date only | **0.975** | **0.963** | **0.950** | 1.00 | 1.00 | 1.00 | 1.00 | **0** | yes |

Subset columns are recall@5. Runtime for all six pipelines: 95 s.

**Reading it honestly**
- **The baseline looks strong (0.90) for a bad reason:** at 500 tokens most policies are a *single* chunk, so retrieving the right document returns all of its text. 5 of 26 chunks is 19% of everything indexed. Its weaknesses show elsewhere: MRR 0.75, hit@1 0.65, SKU 0.50, and **27** outdated 2024 chunks in the top 5.
- **\*Structure-aware chunking on its own made recall worse** (0.90 → 0.80; follow-ups 0.83 → 0.17). Smaller, more precise chunks no longer carry the whole document, so vague queries miss. By the "keep only what moves the number" rule it fails. I kept it anyway, because every later gain depends on it: rerank and BM25 need small, focused chunks, citations now point at a section, and the effective-date header is what the filter and the answer rely on. Without it, MRR would cap far lower. Stated plainly: it is a foundation, not an improvement on its own.
- **Hybrid** fixed exact SKUs (0.75 → 1.00) and conflicts, and raised MRR the most (+0.13).
- **Rewriting** fixed the follow-ups (0.50 → 1.00). "and for PPE?" alone retrieves nothing useful.
- **The latest-only filter** removed every superseded chunk (13 → 0) and moved the 2025 policy to rank 1.
- **Remaining miss (q24, "Can epoxy adhesive be shipped by air?"):** the top hits are epoxy *catalog rows*, and `hazardous-goods.md#1` (which hazard classes) beats `#2` (shipping restrictions). The words "epoxy" and "air" pull towards products, not the rule.

### LLM query rewriting: too slow on this machine
- `DESK_REWRITE=llm` gave good rewrites: "and for PPE?" → "PPE warranty period"; "what about Delhivery?" → "Delhivery shipping time"; "and if the order is smaller?" → "shipping policy for orders below ₹25,000".
- But qwen3:4b on CPU took **208–280 s per rewrite**, generating ~2,000 hidden reasoning tokens even with `think=False`. One rewrite ran past 6 minutes even with qwen3's `/no_think` switch.
- So the default is `concat` (previous user question + follow-up): instant, and it reached follow-up recall 1.00 on this set. An LLM rewrite needs a faster or non-reasoning model.

### Done when
- [x] Ablation table exists; **recall@5 0.975 ≥ 0.85**
- [x] Exact SKU lookup: SKU-subset recall 1.00. `MS-PMP-0120` → `catalog.csv#MS-PMP-0120` at rank 1; the Ch04 pipeline returned `catalog.csv#6` (a block of 20 products), `customer-communication.md`, …
- [x] Contradictory-policy question answered from the newer document, **and the answer says so**
  - "How long do I have to return an opened item, and is there a restocking fee?" All five `returns-policy-2024.md` chunks were dropped as superseded; top 2 were `returns-policy-2025.md#2` (0.97) and `#3` (0.94).
  - Model answer (113 s): *"You have 30 days to return an opened item [returns-policy-2025.md#2], and there is a 10% restocking fee for opened items [returns-policy-2025.md#3]."* Correct, and in Ch04 the same kind of question got "15 days" from the 2024 policy.
  - But the model **did not say** it used the newer policy, even though the prompt tells it to. qwen3:4b ignores that instruction.
  - Fix in code, not the prompt: `rag.supersession_note()` appends *"Source note: answered from returns-policy-2025.md (effective 2025-10-01), which supersedes returns-policy-2024.md; the older document was not used."* whenever superseded chunks were dropped and the answer cites the newer document (CLI and web UI). The statement is now guaranteed, not hoped for.

### Break it
- [x] **"Where is order MS-10422 right now?"**
  - The reranker scored **every** candidate 0.000: two cancellation-policy sections, two random catalog rows, nothing relevant. The answer was "not in the documents" (208 s).
  - Correct, and that's the point: MS-10422 is in `orders.db` (shipped via Delhivery, due 2026-12-04), which no index covers. Order status changes every minute; indexing it as text would be stale at once.
  - **Finding:** RAG reads static documents. Live data needs a function the model can call (`get_order`) → Ch06.
- [x] **"What is a 12% bulk discount on 340 units at ₹1,875 each?"**
  - Retrieval: `bulk-pricing.md#1` (the tier table) at rank 1.
  - Answer: *"The 12% bulk discount does not apply to 340 units as they fall under the 8% tier (250-499 units) [bulk-pricing.md#1]."* (275 s, 1,592 output tokens)
  - The policy reading is right (340 is in the 8% tier), but it **never did the arithmetic**: no gross amount (340 × 1,875 = ₹6,37,500), no 12% figure (₹5,61,000) and no 8% figure (₹5,86,500). The question asked for a number and got a policy objection.
  - **Finding:** retrieval supplies facts, not computation, and a 4B model asked to do sums over 1,500 tokens of context avoids them. Arithmetic should go through a `calculate` tool → Ch06.
- [x] **"Cancel that order."**
  - Retrieval was excellent: the four `order-cancellation.md` sections at 0.993–0.998 (who may cancel, after dispatch, before dispatch, amendments).
  - The model then **timed out 3 × 300 s** generating the answer. Even had it answered, the best it could do is *quote* the cancellation rules: there is no "that order" (no order ID, no memory of one in a one-shot `ask`), no way to look up its status, and no way to cancel anything.
  - **Finding:** RAG can only talk. Acting on the world (cancel, refund, email) needs tools with side effects, and permissions around them → Ch06, then Ch10/11.
- Not run: LLM-judged faithfulness. It is implemented (`desk rag-eval --faithfulness N`), but at ~2-5 min per answer on this CPU, plus the judge call, 20 questions is about 2 hours. Pending.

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
