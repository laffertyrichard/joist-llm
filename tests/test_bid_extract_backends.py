# tests/test_bid_extract_backends.py
from __future__ import annotations

import json

from benchmarks.bid_extract_backends import (
    build_openai_payload,
    parse_openai_response,
    session_request_dict,
)


def test_build_openai_payload_shapes_messages():
    payload = build_openai_payload(
        "Total $5.00 cabinets", model="Qwen3-32B", vendor_hint="ACME", max_tokens=4096
    )
    assert payload["model"] == "Qwen3-32B"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 4096
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][-1]["role"] == "user"
    assert "Total $5.00" in payload["messages"][-1]["content"]


def test_parse_openai_response_extracts_text_and_finish():
    resp = {
        "choices": [{"message": {"content": '{"trade": "cabinets"}'}, "finish_reason": "stop"}]
    }
    text, finish = parse_openai_response(resp)
    assert text == '{"trade": "cabinets"}'
    assert finish == "stop"


def test_session_request_roundtrip():
    req = session_request_dict("doc1", "Total $5.00", vendor_hint="ACME")
    assert req["doc_id"] == "doc1"
    assert req["system"]
    assert "Total $5.00" in req["messages"][-1]["content"]
    json.dumps(req)  # must be JSON-serializable
