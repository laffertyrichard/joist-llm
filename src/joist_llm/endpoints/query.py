from __future__ import annotations

import json

from fastapi import HTTPException

from joist_llm.prompts import render_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, QueryRequest, QueryResponse


async def handle_query(
    request: QueryRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
) -> QueryResponse:
    context_str = json.dumps(request.context) if request.context else "None provided"
    prompt = render_prompt("nl_query", question=request.question, context=context_str)
    model = model_router.model_for_task("query")

    result = await provider.complete(
        messages=[ChatMessage(role="user", content=prompt)],
        model=model,
        temperature=0.1,
        json_mode=True,
    )

    try:
        cleaned = result.content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        answer = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Model returned invalid JSON: {e}")

    return QueryResponse(answer=answer, raw_response=result.content, model=model)
