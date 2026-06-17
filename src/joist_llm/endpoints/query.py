from __future__ import annotations

import json

from fastapi import HTTPException

from joist_llm.endpoints import parse_json_response
from joist_llm.prompts import render_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import IndexUnavailableError, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, QueryRequest, QueryResponse


async def handle_query(
    request: QueryRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> QueryResponse:
    try:
        ctx = retriever.retrieve_context(request.question)
    except IndexUnavailableError as e:
        raise HTTPException(status_code=503, detail=f"RAG index unavailable: {e}")

    context_str = json.dumps(request.context) if request.context else "None provided"
    prompt = render_prompt(
        "nl_query",
        question=request.question,
        context=context_str,
        retrieved=ctx.block or "None found",
    )
    model = model_router.model_for_task("query")

    result = await provider.complete(
        messages=[ChatMessage(role="user", content=prompt)],
        model=model,
        temperature=0.1,
        json_mode=True,
        max_tokens=model_router.settings.max_output_tokens,
    )

    try:
        answer = parse_json_response(result.content)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Model returned invalid JSON: {e}")

    return QueryResponse(
        answer=answer,
        raw_response=result.content,
        model=model,
        sources=ctx.sources,
        grounded=ctx.grounded,
    )
