"""One call to the model, with retries. Raw `ollama` SDK only (Challenges 1-7: no agent frameworks)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx
import ollama

from desk.config import settings

SYSTEM_PROMPT = """You are Desk, the customer-operations assistant for Meridian Supply Co., \
a B2B distributor of industrial supplies (valves, fittings, fasteners, pumps, bearings, hoses, \
electrical, safety gear, chemicals and tools) in India.
You help staff answer customer questions about orders, products and company policy.
Be concise, professional and accurate."""

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(Exception):
    """Raised when the model call fails for good (after retries, or a non-retryable error)."""


@dataclass
class Answer:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int

    @property
    def cost_inr(self) -> float:
        return (self.input_tokens * settings.input_cost_per_mtok
                + self.output_tokens * settings.output_cost_per_mtok) / 1_000_000


def _strip_thinking(text: str) -> str:
    """qwen3 sometimes leaks its reasoning ending in </think> even with think=False."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _call(client: ollama.Client, model: str, question: str, temperature: float | None) -> ollama.ChatResponse:
    if os.getenv("DESK_SIMULATE_429") == "1":  # forced failure for testing the retry path
        raise ollama.ResponseError("simulated rate limit", 429)
    options = {"temperature": temperature} if temperature is not None else None
    return client.chat(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": question}],
        think=False,
        options=options,
    )


def _with_retries(call, log=print, timeout: float | None = None):
    """Run call() with exponential backoff on retryable errors (429/5xx, connection, timeout)."""
    for attempt in range(1, settings.max_retries + 1):
        try:
            return call(), attempt
        except ollama.ResponseError as e:
            if e.status_code not in RETRYABLE_STATUS:
                raise LLMError(f"model error {e.status_code}: {e.error}") from None
            reason = f"HTTP {e.status_code} ({e.error})"
        except (ConnectionError, httpx.ConnectError):
            reason = f"cannot reach Ollama at {settings.ollama_host}"
        except httpx.TimeoutException:
            reason = f"timed out after {timeout or settings.timeout_seconds:.0f}s"

        if attempt == settings.max_retries:
            raise LLMError(f"gave up after {attempt} attempts: {reason}")
        wait = 2 ** (attempt - 1)  # 1s, 2s, 4s ...
        log(f"[retry] attempt {attempt} failed: {reason}. Retrying in {wait}s...")
        time.sleep(wait)
    raise LLMError("unreachable")


def ask(question: str, model: str | None = None, temperature: float | None = None,
        log=print) -> Answer:
    model = model or settings.model
    client = ollama.Client(host=settings.ollama_host, timeout=settings.timeout_seconds)
    start = time.perf_counter()
    resp, attempts = _with_retries(lambda: _call(client, model, question, temperature), log)
    return Answer(
        text=_strip_thinking(resp.message.content or ""),
        input_tokens=resp.prompt_eval_count or 0,
        output_tokens=resp.eval_count or 0,
        latency_s=time.perf_counter() - start,
        attempts=attempts,
    )


# --------------------------------------------------------------------------- Challenge 3: structured output

def complete(messages: list[dict], model: str | None = None, temperature: float | None = 0,
             format: dict | None = None, timeout: float | None = None, log=print) -> Answer:
    """One non-streaming call with a full message list. With `format`, output is constrained to that
    JSON schema (Ollama's JSON-schema mode) and the reply text is the raw JSON string."""
    model = model or settings.model
    timeout = timeout or settings.extract_timeout_seconds
    client = ollama.Client(host=settings.ollama_host, timeout=timeout)
    options = {"num_ctx": settings.num_ctx}
    if temperature is not None:
        options["temperature"] = temperature

    def call():
        if os.getenv("DESK_SIMULATE_429") == "1":
            raise ollama.ResponseError("simulated rate limit", 429)
        return client.chat(model=model, messages=messages, format=format, think=False, options=options)

    start = time.perf_counter()
    resp, attempts = _with_retries(call, log, timeout)
    return Answer(
        text=_strip_thinking(resp.message.content or ""),
        input_tokens=resp.prompt_eval_count or 0,
        output_tokens=resp.eval_count or 0,
        latency_s=time.perf_counter() - start,
        attempts=attempts,
    )


def chat_json(messages: list[dict], schema: dict, model: str | None = None,
              temperature: float | None = 0, log=print) -> Answer:
    """Challenge 3: a call whose output is constrained to `schema`. Validating it is the caller's job."""
    return complete(messages, model, temperature, format=schema, log=log)


# --------------------------------------------------------------------------- Challenge 2: streaming

@dataclass
class StreamUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    first_token_s: float | None = None  # time until the first visible answer token


_think_supported: dict[str, bool] = {}  # model -> does it accept think=True


def stream_chat(messages: list[dict], on_token, on_thinking=None, model: str | None = None,
                temperature: float | None = None, log=print) -> StreamUsage:
    """Send the full message list and stream the reply.

    on_token(text)    called for each piece of the visible answer
    on_thinking(text) called for each piece of reasoning (models like qwen3), if given
    Retries (with backoff) only happen before the first chunk arrives; a stream that
    breaks halfway cannot be retried safely, because part of the answer is already on screen.
    """
    model = model or settings.model
    client = ollama.Client(host=settings.ollama_host, timeout=settings.timeout_seconds)
    options = {"num_ctx": settings.num_ctx}
    if temperature is not None:
        options["temperature"] = temperature

    start = time.perf_counter()
    usage = StreamUsage()

    attempt = 0
    while True:
        attempt += 1
        think = _think_supported.get(model, True)
        try:
            if os.getenv("DESK_SIMULATE_429") == "1":
                raise ollama.ResponseError("simulated rate limit", 429)
            stream = client.chat(model=model, messages=messages, stream=True,
                                 think=True if think else None, options=options)
            first = next(stream)  # the HTTP request actually happens here
            break
        except ollama.ResponseError as e:
            if e.status_code == 400 and "think" in str(e.error).lower() and think:
                _think_supported[model] = False  # model can't think: retry at once without it
                attempt -= 1
                continue
            if e.status_code not in RETRYABLE_STATUS:
                raise LLMError(f"model error {e.status_code}: {e.error}") from None
            reason = f"HTTP {e.status_code} ({e.error})"
        except (ConnectionError, httpx.ConnectError):
            reason = f"cannot reach Ollama at {settings.ollama_host}"
        except httpx.TimeoutException:
            reason = f"timed out after {settings.timeout_seconds:.0f}s waiting for the first token"
        if attempt >= settings.max_retries:
            raise LLMError(f"gave up after {attempt} attempts: {reason}")
        wait = 2 ** (attempt - 1)
        log(f"[retry] attempt {attempt} failed: {reason}. Retrying in {wait}s...")
        time.sleep(wait)

    def handle(chunk) -> None:
        msg = chunk.message
        if msg.thinking and on_thinking:
            on_thinking(msg.thinking)
        if msg.content:
            if usage.first_token_s is None:
                usage.first_token_s = time.perf_counter() - start
            on_token(msg.content)
        if chunk.done:
            usage.input_tokens = chunk.prompt_eval_count or 0
            usage.output_tokens = chunk.eval_count or 0

    try:
        handle(first)
        for chunk in stream:
            handle(chunk)
    except (ConnectionError, httpx.HTTPError) as e:
        raise LLMError(f"stream interrupted: {e}") from None

    usage.latency_s = time.perf_counter() - start
    return usage
