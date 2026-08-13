#!/usr/bin/env python3
"""Interactive terminal chat for the local OpenAI-compatible MLX server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "http://127.0.0.1:8082/v1"
DEFAULT_MODEL = "mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq"
HELP = "Commands: /clear resets conversation history; /quit exits; /help shows this message."


class ChatError(RuntimeError):
    """A user-facing local chat error."""


def completion_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return f"{normalized}/chat/completions"


def build_payload(
    messages: list[dict[str, str]], model: str, max_tokens: int, thinking: bool
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }


def extract_content(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChatError("MLX returned an unexpected response shape") from exc
    if not isinstance(content, str) or not content.strip():
        raise ChatError("MLX returned an empty response")
    return content.strip()


def request_reply(
    url: str,
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int,
    thinking: bool,
    timeout: float,
) -> str:
    payload = build_payload(messages, model, max_tokens, thinking)
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace").strip()
        raise ChatError(f"MLX returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise ChatError(f"Cannot reach MLX at {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise ChatError("MLX returned invalid JSON") from exc
    return extract_content(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("MLX_CHAT_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("MLX_CHAT_MODEL", DEFAULT_MODEL))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--think", action="store_true", help="Enable Qwen thinking mode")
    return parser.parse_args()


def handle_command(prompt: str, messages: list[dict[str, str]]) -> bool | None:
    if prompt in {"/quit", "/exit"}:
        return False
    if prompt == "/clear":
        messages.clear()
        print("Conversation cleared.\n")
        return True
    if prompt == "/help":
        print(f"{HELP}\n")
        return True
    return None


def chat(args: argparse.Namespace) -> int:
    url = completion_url(args.base_url)
    messages: list[dict[str, str]] = []
    mode = "thinking" if args.think else "no-think"
    print(f"MLX chat: {args.model} ({mode})")
    print(f"Endpoint: {url}")
    print(f"{HELP}\n")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        command_result = handle_command(prompt, messages)
        if command_result is False:
            return 0
        if command_result is True or not prompt:
            continue
        messages.append({"role": "user", "content": prompt})
        try:
            answer = request_reply(
                url, messages, args.model, args.max_tokens, args.think, args.timeout
            )
        except ChatError as exc:
            messages.pop()
            print(f"Error: {exc}\n", file=sys.stderr)
            continue
        messages.append({"role": "assistant", "content": answer})
        print(f"\nMLX: {answer}\n")


if __name__ == "__main__":
    raise SystemExit(chat(parse_args()))
