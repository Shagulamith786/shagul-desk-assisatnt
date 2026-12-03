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
- [ ] Five emails -> order lines, three runs, compare formats
- [ ] 40 turns, then ask about turn 2 (parked for Ch09)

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
