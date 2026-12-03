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
- [ ] "What is Meridian's return window for opened items?"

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
- [ ] Count invented SKUs for products described in words
- [ ] Policy question in chat: how confident, how unsourced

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
