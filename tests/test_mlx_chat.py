from __future__ import annotations

import pytest

from scripts.mlx_chat import ChatError, build_payload, completion_url, extract_content


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://127.0.0.1:8082", "http://127.0.0.1:8082/v1/chat/completions"),
        ("http://127.0.0.1:8082/v1/", "http://127.0.0.1:8082/v1/chat/completions"),
    ],
)
def test_completion_url_normalizes_base_url(base_url: str, expected: str) -> None:
    assert completion_url(base_url) == expected


def test_build_payload_disables_thinking() -> None:
    messages = [{"role": "user", "content": "Hello"}]

    payload = build_payload(messages, "test-model", 512, thinking=False)

    assert payload == {
        "model": "test-model",
        "messages": messages,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_extract_content_rejects_empty_response() -> None:
    response = {"choices": [{"message": {"content": ""}}]}

    with pytest.raises(ChatError, match="empty response"):
        extract_content(response)
