# benchmarks/bid_extract_backends.py
"""Extraction backends. `mlx` = OpenAI-compatible local server (the candidates).
`session` = the in-session Claude oracle, served via a two-phase file handoff:
the runner writes session_request_dict(...) per doc; the agent writes the JSON
answer; the runner ingests it. This module owns payload shaping + response parse.
"""

from __future__ import annotations

import time

import httpx

from benchmarks.bid_extract_prompt import build_messages

DEFAULT_BASE_URL = "http://127.0.0.1:7100/v1"
TEMPERATURE = 0.0


def build_openai_payload(
    document_text,
    model,
    *,
    vendor_hint=None,
    project_hint=None,
    max_tokens=4096,
    chat_template_kwargs=None,
    extra_system=None,
) -> dict:
    system, messages = build_messages(document_text, vendor_hint, project_hint, extra_system)
    payload = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, *messages],
    }
    # e.g. {"enable_thinking": False} to suppress Qwen3 dense-model reasoning, which
    # otherwise burns the token budget before emitting the JSON answer.
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    return payload


def parse_openai_response(resp: dict) -> tuple[str, str | None]:
    # A thinking model that runs out of budget mid-reasoning returns a message with
    # only `reasoning` and no `content` key — use .get so that degrades to "" (→ the
    # gate flags an empty/truncated answer) instead of a KeyError that kills the run.
    choice = resp["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason")


def session_request_dict(doc_id, document_text, *, vendor_hint=None, project_hint=None) -> dict:
    """The handoff bundle the agent fills. Keeps system+messages so the agent
    applies the exact same prompt as the mlx backend."""
    system, messages = build_messages(document_text, vendor_hint, project_hint)
    return {"doc_id": doc_id, "system": system, "messages": messages}


def extract_bid_mlx(
    document_text,
    *,
    model,
    base_url=DEFAULT_BASE_URL,
    vendor_hint=None,
    project_hint=None,
    max_tokens=4096,
    timeout_s=300,
    chat_template_kwargs=None,
    extra_system=None,
) -> dict:
    """Call the local OpenAI-compatible MLX server. Returns
    {raw, finish_reason, wall_s, error}."""
    payload = build_openai_payload(
        document_text,
        model,
        vendor_hint=vendor_hint,
        project_hint=project_hint,
        max_tokens=max_tokens,
        chat_template_kwargs=chat_template_kwargs,
        extra_system=extra_system,
    )
    start = time.perf_counter()
    try:
        r = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=timeout_s)
        r.raise_for_status()
        raw, finish = parse_openai_response(r.json())
        return {
            "raw": raw,
            "finish_reason": finish,
            "wall_s": round(time.perf_counter() - start, 1),
            "error": "",
        }
    except Exception as e:  # noqa: BLE001 — one bad doc must not kill the run
        return {
            "raw": "",
            "finish_reason": None,
            "wall_s": round(time.perf_counter() - start, 1),
            "error": f"{type(e).__name__}: {e}",
        }
