from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

from joist_llm.prompts import render_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ParseRequest, ParseResponse

router = APIRouter()


def _parse_json_response(raw: str) -> dict:
    """Parse JSON from LLM response, stripping markdown fences if present."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


async def handle_parse(
    request: ParseRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
) -> ParseResponse:
    if not request.text:
        raise HTTPException(status_code=400, detail="text is required")

    prompt = render_prompt("parse_document", text=request.text)
    model = model_router.model_for_task("parse")

    from joist_llm.schemas import ChatMessage

    result = await provider.complete(
        messages=[ChatMessage(role="user", content=prompt)],
        model=model,
        temperature=0.1,
        json_mode=True,
    )

    try:
        parsed = _parse_json_response(result.content)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=422,
            detail=f"Model returned invalid JSON: {e}",
        )

    return ParseResponse(parsed=parsed, raw_response=result.content, model=model)
