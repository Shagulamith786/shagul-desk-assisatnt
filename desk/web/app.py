"""Desk web UI: an HTTP API plus a single-page front end over everything built in Challenges 1-5.

Run: `desk serve` (default http://127.0.0.1:8000). Local, single-user. Challenge 15 later adds
identity, tenants, background jobs, a gateway and scaling; this is only the UI layer.

Endpoints
  GET  /api/health                  Ollama, models, indexes, data
  POST /api/ask                     Ch01 (no retrieval) / Ch04 naive / Ch05 advanced RAG, one shot
  POST /api/retrieve                retrieval only: ranked chunks for any pipeline settings
  POST /api/chat/{sid}/message      Ch02 chat turn, streamed as server-sent events (Ch04/05 RAG optional)
  GET  /api/chat/{sid}              conversation so far;  POST /api/chat/{sid}/reset
  GET  /api/sessions                saved sessions;  POST /api/chat/{sid}/save/{name};  POST /api/chat/{sid}/load/{name}
  GET  /api/emails, /api/emails/{id}
  POST /api/extract                 Ch03 email -> validated OrderRequest (repair loop included)
  GET  /api/results/extraction      Ch03 accuracy report on the hand labels
  GET  /api/results/rag             Ch05 ablation table + per-question retrieval
  GET  /api/doc/{file}              a policy document (for citation links);  GET /api/chunk/{id}
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from desk import rag
from desk.config import DATA_DIR, settings

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Desk", description="Meridian Supply Co. customer-operations assistant (Challenges 1-5)")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# --------------------------------------------------------------------------- helpers

class PipelineIn(BaseModel):
    mode: str = "advanced"       # none | naive | advanced
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True
    latest_only: bool = True
    k: int = 5

    def config(self) -> rag.RetrievalConfig:
        if self.mode == "naive":
            return rag.RetrievalConfig.naive(k=self.k)
        return replace(rag.RetrievalConfig(chunking=settings.chunking, k=self.k), hybrid=self.hybrid,
                       rerank=self.rerank, rewrite=self.rewrite, latest_only=self.latest_only)


def _hit(h: rag.Hit) -> dict:
    c = h.chunk
    return {"id": c.id, "source": c.source, "kind": c.kind, "title": c.title, "section": c.section,
            "effective_date": c.effective_date, "superseded_by": c.superseded_by, "score": round(h.score, 4),
            "text": c.text}


def _usage(a) -> dict:
    return {"input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
            "latency_s": round(a.latency_s, 1), "attempts": a.attempts, "cost_inr": a.cost_inr}


def _retrieve(question: str, history: list[dict] | None, p: PipelineIn) -> rag.RetrievalResult:
    try:
        return rag.Retriever(p.config()).search(question, history or None)
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))


# --------------------------------------------------------------------------- health

@app.get("/api/health")
def health() -> dict:
    import ollama
    out = {"model": settings.model, "embed_model": settings.embed_model, "ollama": False, "models": {},
           "indexes": {}, "data": {}}
    try:
        names = {m.model for m in ollama.Client(host=settings.ollama_host, timeout=5).list().models}
        out["ollama"] = True
        for m in (settings.model, settings.embed_model):
            out["models"][m] = m in names or f"{m}:latest" in names
    except Exception as e:  # noqa: BLE001 - report any connection problem
        out["ollama_error"] = str(e)
    for ch in ("fixed", "structure"):
        p = settings.vector_dir / ch / "chunks.json"
        out["indexes"][ch] = len(json.loads(p.read_text())) if p.exists() else 0
    out["data"] = {"policies": len(list((DATA_DIR / "policies").glob("*.md"))),
                   "emails": len(list((DATA_DIR / "emails").glob("*.txt")))}
    return out


# --------------------------------------------------------------------------- ask & retrieve

class AskIn(PipelineIn):
    question: str
    temperature: float | None = None


@app.post("/api/ask")
def ask(body: AskIn) -> dict:
    from desk.llm import LLMError, ask as plain_ask, complete
    if not body.question.strip():
        raise HTTPException(400, "question is empty")
    try:
        if body.mode == "none":  # Challenge 1: the model alone
            a = plain_ask(body.question, temperature=body.temperature, log=lambda _m: None)
            return {"answer": a.text, "hits": [], "usage": _usage(a), "pipeline": "no retrieval (Ch01)"}
        res = _retrieve(body.question, None, body)
        msgs = [{"role": "system", "content": rag.RAG_SYSTEM_PROMPT},
                {"role": "user", "content": rag.rag_user_message(body.question, res.hits)}]
        a = complete(msgs, temperature=0 if body.temperature is None else body.temperature, log=lambda _m: None)
    except LLMError as e:
        raise HTTPException(502, str(e))
    note = rag.supersession_note(a.text, res)
    return {"answer": a.text + (f"\n\n{note}" if note else ""), "hits": [_hit(h) for h in res.hits], "query": res.query,
            "dropped_superseded": res.dropped_superseded, "citation_problems": rag.check_citations(a.text, res.hits),
            "usage": _usage(a), "pipeline": body.config().label()}


class RetrieveIn(PipelineIn):
    query: str
    history: list[dict] = []


@app.post("/api/retrieve")
def retrieve(body: RetrieveIn) -> dict:
    t = time.perf_counter()
    res = _retrieve(body.query, body.history, body)
    return {"query": res.query, "rewritten": res.rewritten, "dropped_superseded": res.dropped_superseded,
            "hits": [_hit(h) for h in res.hits], "pipeline": body.config().label(),
            "latency_s": round(time.perf_counter() - t, 2)}


@app.get("/api/doc/{name}")
def doc(name: str) -> dict:
    path = DATA_DIR / "policies" / name
    if "/" in name or not path.exists() or path.suffix != ".md":
        raise HTTPException(404, "no such policy document")
    return {"name": name, "text": path.read_text()}


@app.get("/api/chunk/{chunk_id:path}")
def chunk(chunk_id: str) -> dict:
    for ch in (settings.chunking, "fixed"):
        try:
            idx = rag.Index.load(ch)
        except FileNotFoundError:
            continue
        for c in idx.chunks:
            if c.id == chunk_id:
                return _hit(rag.Hit(c, 0.0)) | {"chunking": ch}
    raise HTTPException(404, "no such chunk")


# --------------------------------------------------------------------------- chat (Ch02 + RAG), streamed

class ChatState:
    def __init__(self) -> None:
        from desk.chat import Session
        self.session = Session()
        self.lock = threading.Lock()


SESSIONS: dict[str, ChatState] = {}


def _state(sid: str) -> ChatState:
    if sid not in SESSIONS:
        SESSIONS[sid] = ChatState()
    return SESSIONS[sid]


def _messages_out(st: ChatState) -> dict:
    s = st.session
    return {"messages": [m for m in s.messages if m["role"] != "system"], "turns": s.turns,
            "total_input_tokens": s.total_in, "total_output_tokens": s.total_out}


@app.post("/api/chat/new")
def chat_new() -> dict:
    sid = uuid.uuid4().hex[:12]
    _state(sid)
    return {"sid": sid}


@app.get("/api/chat/{sid}")
def chat_get(sid: str) -> dict:
    return _messages_out(_state(sid))


@app.post("/api/chat/{sid}/reset")
def chat_reset(sid: str) -> dict:
    _state(sid).session.reset()
    return _messages_out(_state(sid))


class ChatIn(PipelineIn):
    message: str
    temperature: float | None = None


def _sse(event: str, data) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@app.post("/api/chat/{sid}/message")
def chat_message(sid: str, body: ChatIn) -> StreamingResponse:
    from desk.chat import CHAT_RAG_SYSTEM_PROMPT, CHAT_SYSTEM_PROMPT, apply_window
    from desk.llm import LLMError, stream_chat

    st = _state(sid)
    if not body.message.strip():
        raise HTTPException(400, "message is empty")
    if not st.lock.acquire(blocking=False):
        raise HTTPException(409, "this conversation is already answering")

    use_rag = body.mode != "none"
    s = st.session
    wanted = CHAT_RAG_SYSTEM_PROMPT if use_rag else CHAT_SYSTEM_PROMPT
    if s.messages and s.messages[0]["role"] == "system":
        s.messages[0]["content"] = wanted  # switching RAG on/off mid-conversation switches the rules
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            history = [m for m in s.messages if m["role"] != "system"]
            s.messages.append({"role": "user", "content": body.message})
            to_send, dropped = apply_window(s.messages, settings.history_token_limit, settings.pin_first_message)
            if dropped:
                events.put(("window", {"dropped": dropped, "limit": settings.history_token_limit}))
            hits = []
            if use_rag:
                events.put(("status", {"text": "retrieving" + (" (rewriting follow-up)" if body.rewrite and history and body.mode == "advanced" else "")}))
                res = rag.Retriever(body.config()).search(body.message, history or None)
                hits = res.hits
                to_send = to_send[:-1] + [{"role": "user", "content": rag.rag_user_message(body.message, hits)}]
                events.put(("retrieval", {"query": res.query, "rewritten": res.rewritten,
                                          "dropped_superseded": res.dropped_superseded,
                                          "hits": [_hit(h) for h in hits], "pipeline": body.config().label()}))
            events.put(("status", {"text": "thinking"}))
            reply: list[str] = []
            thinking = {"n": 0}

            def on_thinking(t: str) -> None:
                thinking["n"] += len(t)
                events.put(("thinking", {"chars": thinking["n"]}))

            def on_token(t: str) -> None:
                reply.append(t)
                events.put(("token", {"text": t}))

            usage = stream_chat(to_send, on_token, on_thinking, temperature=body.temperature, log=lambda _m: None)
            answer = "".join(reply).strip()
            note = rag.supersession_note(answer, res) if use_rag else ""
            if note:
                events.put(("token", {"text": "\n\n" + note}))
                answer += "\n\n" + note
            s.messages.append({"role": "assistant", "content": answer})
            s.turns += 1
            s.total_in += usage.input_tokens
            s.total_out += usage.output_tokens
            events.put(("done", {"usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                                           "latency_s": round(usage.latency_s, 1),
                                           "first_token_s": round(usage.first_token_s or 0, 1)},
                                 "turns": s.turns, "total_tokens": s.total_in + s.total_out,
                                 "sent_messages": len(to_send),
                                 "citation_problems": rag.check_citations(answer, hits) if use_rag else []}))
        except (LLMError, FileNotFoundError) as e:
            if s.messages and s.messages[-1]["role"] == "user":
                s.messages.pop()  # forget the unanswered question so history stays consistent
            events.put(("error", {"message": str(e)}))
        except Exception as e:  # noqa: BLE001
            if s.messages and s.messages[-1]["role"] == "user":
                s.messages.pop()
            events.put(("error", {"message": f"{type(e).__name__}: {e}"}))
        finally:
            events.put(None)
            st.lock.release()

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield b": keep-alive\n\n"  # the model can be silent for minutes on CPU
                continue
            if item is None:
                return
            yield _sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/sessions")
def sessions() -> dict:
    d = settings.sessions_dir
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            j = json.loads(p.read_text())
            out.append({"name": p.stem, "turns": j.get("turns", 0), "saved_at": j.get("saved_at")})
        except (json.JSONDecodeError, OSError):
            continue
    return {"sessions": out}


@app.post("/api/chat/{sid}/save/{name}")
def chat_save(sid: str, name: str) -> dict:
    try:
        return {"saved": _state(sid).session.save(name)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/chat/{sid}/load/{name}")
def chat_load(sid: str, name: str) -> dict:
    try:
        _state(sid).session.load(name)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(404, str(e))
    return _messages_out(_state(sid))


# --------------------------------------------------------------------------- extraction (Ch03)

@app.get("/api/emails")
def emails() -> dict:
    from desk.extract import load_emails
    out = []
    for eid, text in load_emails():
        subj = next((ln[9:] for ln in text.splitlines() if ln.startswith("Subject: ")), "")
        frm = next((ln[6:] for ln in text.splitlines() if ln.startswith("From: ")), "")
        out.append({"id": eid, "subject": subj, "from": frm})
    return {"emails": out}


@app.get("/api/emails/{eid}")
def email(eid: str) -> dict:
    from desk.extract import load_emails
    found = dict(load_emails([eid]))
    if eid not in found:
        raise HTTPException(404, "no such email")
    saved = None
    p = settings.results_dir / "results.jsonl"
    if p.exists():
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            if r["email_id"] == eid:
                saved = r
    labels = json.loads((DATA_DIR / "labels" / "extraction-labels.json").read_text())
    return {"id": eid, "text": found[eid], "saved_result": saved, "label": labels.get(eid)}


class ExtractIn(BaseModel):
    text: str
    email_id: str = "pasted"


@app.post("/api/extract")
def extract(body: ExtractIn) -> dict:
    from desk.extract import extract_email
    if not body.text.strip():
        raise HTTPException(400, "email text is empty")
    r = extract_email(body.email_id, body.text, log=lambda _m: None)
    return {"ok": r.ok, "data": r.data.model_dump(mode="json") if r.ok else None, "attempts": r.attempts,
            "errors": r.errors, "raw": r.raw, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "latency_s": round(r.latency_s, 1), "status": "valid" if r.ok else "needs_review"}


@app.get("/api/results/extraction")
def results_extraction() -> dict:
    from desk.evaluate import accuracy_data
    d = accuracy_data()
    if d is None:
        raise HTTPException(404, "no extraction results yet - run: desk extract")
    return d


@app.get("/api/results/rag")
def results_rag() -> dict:
    out_dir = settings.results_dir / "ch05"
    md = out_dir / "ablation.md"
    if not md.exists():
        raise HTTPException(404, "no ablation yet - run: desk rag-eval")
    per_q = json.loads((out_dir / "per_question.json").read_text()) if (out_dir / "per_question.json").exists() else {}
    golden = json.loads((DATA_DIR / "labels" / "rag-golden.json").read_text())["questions"]
    faith = []
    fp = out_dir / "faithfulness.jsonl"
    if fp.exists():
        faith = [json.loads(ln) for ln in fp.read_text().splitlines() if ln]
    return {"ablation_md": md.read_text(), "per_question": per_q, "golden": golden, "faithfulness": faith}
