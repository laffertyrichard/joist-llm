from __future__ import annotations

import json

from fastapi import HTTPException

from joist_llm.prompts import render_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, TransformRequest, TransformResponse


async def handle_transform(
    request: TransformRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
) -> TransformResponse:
    schema_str = json.dumps(request.target_schema, indent=2)
    prompt = render_prompt("transform_data", text=request.text, schema=schema_str)
    model = model_router.model_for_task("transform")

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
        transformed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Model returned invalid JSON: {e}")

    return TransformResponse(transformed=transformed, raw_response=result.content, model=model)
