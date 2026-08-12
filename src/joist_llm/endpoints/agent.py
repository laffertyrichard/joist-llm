from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from joist_llm.agent.models import AgentEvent
from joist_llm.agent.policy import AuthorizationError
from joist_llm.agent.runtime import AgentRuntime, AgentSession

router = APIRouter(prefix="/agent", tags=["agent"])


class StartCleanupRequest(BaseModel):
    workspace_root: str
    request: str = "Clean up this repository and my local models."


class PlanDecisionRequest(BaseModel):
    plan_id: str
    manifest_digest: str


def get_agent_runtime_dependency() -> AgentRuntime:
    from joist_llm.main import get_agent_runtime

    return get_agent_runtime()


def get_active_model_ids_dependency() -> set[str]:
    from joist_llm.main import get_settings

    settings = get_settings()
    return {settings.small_model, settings.large_model, settings.vision_model}


RuntimeDependency = Annotated[AgentRuntime, Depends(get_agent_runtime_dependency)]
ActiveModelsDependency = Annotated[set[str], Depends(get_active_model_ids_dependency)]


@router.post("/sessions", response_model=AgentSession, status_code=status.HTTP_201_CREATED)
async def start_cleanup_session(
    request: StartCleanupRequest,
    runtime: RuntimeDependency,
    active_models: ActiveModelsDependency,
) -> AgentSession:
    try:
        return await run_in_threadpool(
            runtime.start,
            request.workspace_root,
            request.request,
            active_model_ids=active_models,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/sessions", response_model=list[AgentSession])
async def list_cleanup_sessions(runtime: RuntimeDependency) -> list[AgentSession]:
    return runtime.list()


@router.get("/sessions/{session_id}", response_model=AgentSession)
async def get_cleanup_session(session_id: str, runtime: RuntimeDependency) -> AgentSession:
    try:
        return runtime.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/events", response_model=list[AgentEvent])
async def get_cleanup_events(session_id: str, runtime: RuntimeDependency) -> list[AgentEvent]:
    try:
        return runtime.get(session_id).events
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/approve", response_model=AgentSession)
async def approve_cleanup_session(
    session_id: str,
    decision: PlanDecisionRequest,
    runtime: RuntimeDependency,
) -> AgentSession:
    try:
        return await runtime.approve_and_execute(
            session_id,
            plan_id=decision.plan_id,
            manifest_digest=decision.manifest_digest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (AuthorizationError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/reject", response_model=AgentSession)
async def reject_cleanup_session(
    session_id: str,
    decision: PlanDecisionRequest,
    runtime: RuntimeDependency,
) -> AgentSession:
    try:
        return runtime.reject(
            session_id,
            plan_id=decision.plan_id,
            manifest_digest=decision.manifest_digest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
