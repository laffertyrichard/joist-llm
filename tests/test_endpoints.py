"""Integration tests for endpoints. Requires Ollama running with configured models."""

import pytest
from httpx import ASGITransport, AsyncClient

from joist_llm.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_parse_returns_structured_json(client):
    resp = await client.post(
        "/parse",
        json={"text": "2x4x8 studs, 50 pcs @ $4.50 each\n1/2 inch drywall, 20 sheets @ $12.00"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "parsed" in data
    assert "model" in data
    assert isinstance(data["parsed"], dict)


async def test_query_returns_estimate(client):
    resp = await client.post(
        "/query",
        json={"question": "What does it cost to frame a 1200 sq ft garage in Denver?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert isinstance(data["answer"], dict)
    assert "model" in data


async def test_chat_returns_sse_stream(client):
    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Say hello in one word"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "data:" in body


async def test_chat_non_streaming(client):
    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Say hello in one word"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "content" in data
    assert "model" in data


async def test_transform_converts_text_to_json(client):
    resp = await client.post(
        "/transform",
        json={
            "text": "2x4 studs, 100 pieces at $5.00 each. 1/2 inch plywood, 30 sheets at $45.00.",
            "target_schema": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "number"},
                                "unit_price": {"type": "number"},
                            },
                        },
                    }
                },
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "transformed" in data
    assert isinstance(data["transformed"], dict)
