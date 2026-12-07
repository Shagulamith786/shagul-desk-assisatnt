# Desk - Meridian Supply Co. assistant

Desk is the customer-operations assistant for **Meridian Supply Co.**, a fictional B2B distributor of industrial supplies. It is built step by step through the *Agentic AI Engineering: 15 Progressive Coding Challenges* series. It starts as a one-line question answerer and ends as a multi-user agent service.

## Ground rules
- **Challenges 1-7: no agent frameworks.** Use only a raw model SDK (here, `ollama`).
- **Challenge 8 onward:** any framework, as long as you can explain what it does.
- Tag every finished challenge (`ch01`, `ch02`, ...) and record Break it results in [NOTES.md](NOTES.md).

## Setup

### 1. Install Ollama and pull the models
```bash
brew install ollama          # or download the app from https://ollama.com
ollama serve                 # leave running (not needed if you use the desktop app)
ollama pull qwen3:4b         # chat model; supports tool calling
ollama pull nomic-embed-text # embedding model (Challenges 4-5)
```
Other tool-capable models: `llama3.1:8b`, `qwen3:8b` (better, but slower on CPU-only machines). Set `DESK_MODEL` in `.env` to switch.

### 2. Python environment (3.11+)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

### 3. Check everything
```bash
desk doctor
```

## Layout
```
desk/                   application code (grows each challenge)
  config.py             env-based settings
  cli.py                `desk` command: doctor, ask, chat, extract, accuracy
  llm.py                model calls with retry (plain, streaming, JSON-schema mode)
  chat.py               Ch02 interactive chat
  schema.py             Ch03 OrderRequest schema + validators (multi-intent rule documented here)
  extract.py            Ch03 email -> OrderRequest, repair loop, needs_review
  evaluate.py           Ch03 field-level accuracy + SKU reality check
results/                Ch03 output: results.jsonl, needs_review.jsonl
scripts/
  generate_seed.py      regenerates catalog.csv, orders.db, planted_mismatches.json
data/
  catalog.csv           200 products
  orders.db             500 orders, 25 customers (SQLite)
  policies/             12 policy docs (markdown)
  emails/               30 customer emails
  labels/               hand labels (Ch03: 15 emails)
  planted_mismatches.json   ANSWER KEY for Challenge 12 - never give this to the agent
NOTES.md                Break it results, per challenge
```

## Challenge 3 commands
```bash
desk extract            # all 30 emails -> results/results.jsonl + results/needs_review.jsonl
desk extract 5 11       # re-run selected emails only (others in the files are kept)
desk accuracy -v        # field-level accuracy on the 15 labelled emails, SKU check, list of misses
```

See [data/README.md](data/README.md) for the data schema and the scenarios built into it.
