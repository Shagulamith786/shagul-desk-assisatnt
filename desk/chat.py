"""Challenge 2: interactive chat (Challenge 4 adds naive RAG on every turn).

"Memory" here is nothing more than a list of messages that we resend, in full, every turn.
When it grows past a token budget, the oldest turns are dropped (sliding window).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime

from desk.config import settings
from desk.llm import LLMError, stream_chat

CHAT_SYSTEM_PROMPT = """You are Desk, the customer-operations assistant for Meridian Supply Co., \
a B2B distributor of industrial supplies (valves, fittings, fasteners, pumps, bearings, hoses, \
electrical, safety gear, chemicals and tools) in India. You help Meridian staff with customer \
questions about orders, products and company policy.

Tone: professional, warm and concise. Prefer short answers; use a list only when it helps.

Rules:
- If you don't know something, say so plainly. Do not guess.
- You do NOT have access to Meridian's order database, catalog, stock levels or policy documents. \
If a question needs them, say that you don't have that information instead of inventing order \
details, SKUs, prices or policy terms.
- Use the earlier conversation to resolve follow-up questions such as "the second one"."""

CHAT_RAG_SYSTEM_PROMPT = """You are Desk, the customer-operations assistant for Meridian Supply Co., \
a B2B distributor of industrial supplies in India. You help Meridian staff with customer questions.

Tone: professional, warm and concise.

Each user message comes with context passages retrieved from Meridian's policy documents and product \
catalog. Each passage has a header with its document, effective date and anything it supersedes.
Rules:
- Answer questions about Meridian using ONLY those passages. End every factual sentence with the \
citation of its passage in square brackets, exactly as given, e.g. [warranty.md#2] or [catalog.csv#MS-VLV-0200].
- If passages from different versions of a policy disagree, follow the one with the latest effective \
date and say so, naming the document and date.
- If the passages do not contain the answer, say exactly: not in the documents
- Do not guess numbers, dates, fees, SKUs, order details or contact details.
- Use the earlier conversation to resolve follow-up questions such as "the second one"."""

HELP = """Commands:
  /reset          start a new conversation
  /save <name>    save this conversation to sessions/<name>.json
  /load <name>    load a saved conversation and continue it
  /sessions       list saved conversations
  /help           show this help
  /exit           quit (Ctrl+D also works)"""

TTY = sys.stdout.isatty()
DIM, RESET = ("\033[2m", "\033[0m") if TTY else ("", "")


# --------------------------------------------------------------------------- tokens & window

def estimate_tokens(message: dict) -> int:
    """Rough count (about 4 characters per token, plus per-message overhead). Good enough for budgeting;
    the real counts come back from Ollama after each turn."""
    return len(message["content"]) // 4 + 4


def apply_window(messages: list[dict], limit: int, pin_first: bool) -> tuple[list[dict], int]:
    """Return (messages_to_send, number_of_messages_dropped).

    Always keeps the system prompt and the newest turn. With pin_first, also keeps the very first
    user message (stretch goal). Drops whole turns from the oldest end until it fits in `limit`.
    """
    system = [messages[0]] if messages and messages[0]["role"] == "system" else []
    rest = messages[len(system):]
    pinned = [rest[0]] if pin_first and len(rest) > 1 and rest[0]["role"] == "user" else []
    body = rest[len(pinned):]

    # group into turns: each turn starts at a user message
    turns: list[list[dict]] = []
    for m in body:
        if m["role"] == "user" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)

    budget = limit - sum(map(estimate_tokens, system + pinned))
    kept: list[dict] = []
    used = 0
    for turn in reversed(turns):
        cost = sum(map(estimate_tokens, turn))
        if kept and used + cost > budget:
            break
        kept = turn + kept
        used += cost

    return system + pinned + kept, len(body) - len(kept)


# --------------------------------------------------------------------------- sessions

class Session:
    def __init__(self, system_prompt: str = CHAT_SYSTEM_PROMPT) -> None:
        self.system_prompt = system_prompt
        self.reset()

    def reset(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self.turns = 0
        self.total_in = 0
        self.total_out = 0

    def _path(self, name: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("session name may contain only letters, digits, - and _")
        return settings.sessions_dir / f"{name}.json"

    def save(self, name: str) -> str:
        path = self._path(name)
        settings.sessions_dir.mkdir(exist_ok=True)
        path.write_text(json.dumps({
            "name": name, "model": settings.model, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "turns": self.turns, "total_input_tokens": self.total_in, "total_output_tokens": self.total_out,
            "messages": self.messages,
        }, indent=2, ensure_ascii=False))
        return str(path.relative_to(settings.sessions_dir.parent))

    def load(self, name: str) -> None:
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"no saved session '{name}'")
        data = json.loads(path.read_text())
        self.messages = data["messages"]
        self.turns = data.get("turns", 0)
        self.total_in = data.get("total_input_tokens", 0)
        self.total_out = data.get("total_output_tokens", 0)


# --------------------------------------------------------------------------- the loop

def _handle_command(line: str, session: Session) -> bool:
    """Run a /command. Returns False when the user wants to quit."""
    cmd, _, arg = line.partition(" ")
    arg = arg.strip()
    try:
        if cmd in ("/exit", "/quit"):
            return False
        elif cmd == "/reset":
            session.reset()
            print("[conversation cleared]")
        elif cmd == "/save":
            if not arg:
                print("usage: /save <name>")
            else:
                print(f"[saved to {session.save(arg)}]")
        elif cmd == "/load":
            if not arg:
                print("usage: /load <name>")
            else:
                session.load(arg)
                print(f"[loaded '{arg}': {session.turns} turns]")
                for m in session.messages[-2:]:
                    if m["role"] != "system":
                        print(f"{DIM}{m['role']}: {m['content'][:200]}{RESET}")
        elif cmd == "/sessions":
            names = sorted(p.stem for p in settings.sessions_dir.glob("*.json")) if settings.sessions_dir.exists() else []
            print("saved sessions: " + (", ".join(names) if names else "(none)"))
        elif cmd == "/help":
            print(HELP)
        else:
            print(f"unknown command {cmd}. Type /help")
    except (ValueError, FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f"error: {e}")
    return True


def _chat_turn(session: Session, user_text: str, model: str | None, temperature: float | None,
               show_thinking: bool, store=None, debug: bool = False) -> None:
    session.messages.append({"role": "user", "content": user_text})
    to_send, dropped = apply_window(session.messages, settings.history_token_limit, settings.pin_first_message)
    if dropped:
        print(f"{DIM}[window] history over ~{settings.history_token_limit} tokens: "
              f"dropped {dropped} oldest message(s) from this request{RESET}")

    hits = []
    if store is not None:
        # RAG on every turn. With query rewriting (Ch05) a follow-up such as "what about for bulk?" is
        # first turned into a standalone query using the history; the naive pipeline (Ch04) searches
        # the message exactly as typed. The passages go only into the copy we send; the saved history
        # keeps the plain question.
        from desk import rag
        history = [m for m in session.messages[:-1] if m["role"] != "system"]
        res = store.search(user_text, history)
        hits = res.hits
        to_send = to_send[:-1] + [{"role": "user", "content": rag.rag_user_message(user_text, hits)}]
        if debug:
            if res.rewritten:
                print(f"{DIM}[search query rewritten: {res.query!r}]{RESET}")
            if res.dropped_superseded:
                print(f"{DIM}[dropped superseded: {', '.join(res.dropped_superseded)}]{RESET}")
            print(f"{DIM}[retrieved for {res.query!r}]\n{rag.format_hits(hits)}{RESET}")

    reply: list[str] = []
    state = {"thinking_chars": 0, "answer_started": False}

    def on_thinking(text: str) -> None:
        state["thinking_chars"] += len(text)
        if show_thinking:
            print(f"{DIM}{text}{RESET}", end="", flush=True)
        elif TTY:
            print(f"\r{DIM}thinking... ({state['thinking_chars']} chars){RESET}", end="", flush=True)

    def on_token(text: str) -> None:
        if not state["answer_started"]:
            state["answer_started"] = True
            if state["thinking_chars"] and TTY and not show_thinking:
                print("\r\033[K", end="")  # clear the "thinking..." line
            elif show_thinking:
                print()
            print("desk> ", end="", flush=True)
            text = text.lstrip()
        reply.append(text)
        print(text, end="", flush=True)

    try:
        usage = stream_chat(to_send, on_token, on_thinking, model=model, temperature=temperature,
                            log=lambda m: print(m, file=sys.stderr))
    except LLMError as e:
        session.messages.pop()  # forget the unanswered question so history stays consistent
        print(f"\nerror: {e}", file=sys.stderr)
        return
    except KeyboardInterrupt:
        session.messages.pop()
        print("\n[interrupted: this turn was discarded]")
        return

    answer = "".join(reply).strip()
    session.messages.append({"role": "assistant", "content": answer})
    if store is not None:
        from desk import rag
        print(f"\n{DIM}[sources: {', '.join(f'{h.chunk.id} ({h.score:.2f})' for h in hits)}]{RESET}", end="")
        for problem in rag.check_citations(answer, hits):
            print(f"\n{DIM}[warning: {problem}]{RESET}", end="")
    session.turns += 1
    session.total_in += usage.input_tokens
    session.total_out += usage.output_tokens
    first = f"first word {usage.first_token_s:.1f}s | " if usage.first_token_s is not None else ""
    print(f"\n{DIM}[turn {session.turns}: {usage.input_tokens} in / {usage.output_tokens} out | "
          f"{first}total {usage.latency_s:.1f}s | session total: {session.total_in + session.total_out:,} tokens | "
          f"sent {len(to_send)} msgs]{RESET}\n")


def run_chat(model: str | None = None, temperature: float | None = None, show_thinking: bool = False,
             load: str | None = None, rag: bool = True, debug: bool = False, naive: bool = False) -> int:
    store = None
    if rag:
        from desk.rag import Retriever, config_from_flags
        try:
            store = Retriever(config_from_flags(naive=naive))
        except FileNotFoundError:
            print("[no policy index found - run `desk ingest`; chatting without retrieval]")
    session = Session(CHAT_RAG_SYSTEM_PROMPT if store else CHAT_SYSTEM_PROMPT)
    mode = f"RAG: {store.cfg.label()}" if store else "no retrieval"
    print(f"Desk chat - model {model or settings.model}, {mode}. Type /help for commands, /exit to quit.")
    if load:
        _handle_command(f"/load {load}", session)
    print()
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            if not _handle_command(line, session):
                return 0
            continue
        _chat_turn(session, line, model, temperature, show_thinking, store, debug)
