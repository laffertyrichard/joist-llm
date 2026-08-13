from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from joist_llm.agent.coding_runtime import CodingSession
from joist_llm.agent.models import AgentEvent
from joist_llm.agent.policy import AuthorizationError
from joist_llm.agent.runtime import AgentRuntime, AgentSession
from joist_llm.serving import ConfigurationError, preflight_mlx_coding

router = APIRouter(prefix="/agent", tags=["agent"])


class StartCleanupRequest(BaseModel):
    workspace_root: str
    request: str = "Clean up this repository and my local models."


class StartCodingRequest(BaseModel):
    workspace_root: str
    request: str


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


async def get_coding_model_id_dependency() -> str:
    from joist_llm.main import get_settings

    try:
        resolved = await preflight_mlx_coding(get_settings())
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return resolved.model


CodingModelDependency = Annotated[str, Depends(get_coding_model_id_dependency)]


def require_coding_access(x_joist_agent_token: str = Header(default="")) -> None:
    from joist_llm.main import get_settings

    configured = get_settings().agent_approval_token
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="coding mutations are disabled until JOIST_LLM_AGENT_APPROVAL_TOKEN is set",
        )
    if not secrets.compare_digest(x_joist_agent_token, configured):
        raise HTTPException(status_code=401, detail="invalid coding-agent approval token")


CodingAccessDependency = Annotated[None, Depends(require_coding_access)]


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


@router.post("/coding/sessions", response_model=CodingSession, status_code=status.HTTP_201_CREATED)
async def start_coding_session(
    request: StartCodingRequest,
    runtime: RuntimeDependency,
    coding_model: CodingModelDependency,
    _access: CodingAccessDependency,
) -> CodingSession:
    try:
        return await runtime.start_coding(
            request.workspace_root, request.request, active_model_id=coding_model
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/coding/sessions", response_model=list[CodingSession])
async def list_coding_sessions(
    runtime: RuntimeDependency, _access: CodingAccessDependency
) -> list[CodingSession]:
    return runtime.list_coding()


@router.get("/coding/sessions/{session_id}", response_model=CodingSession)
async def get_coding_session(
    session_id: str, runtime: RuntimeDependency, _access: CodingAccessDependency
) -> CodingSession:
    try:
        return runtime.get_coding(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/coding/sessions/{session_id}/events", response_model=list[AgentEvent])
async def get_coding_events(
    session_id: str, runtime: RuntimeDependency, _access: CodingAccessDependency
) -> list[AgentEvent]:
    try:
        return runtime.get_coding(session_id).events
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/coding/sessions/{session_id}/approve", response_model=CodingSession)
async def approve_coding_session(
    session_id: str,
    decision: PlanDecisionRequest,
    runtime: RuntimeDependency,
    _access: CodingAccessDependency,
) -> CodingSession:
    try:
        return await runtime.approve_coding_and_execute(
            session_id,
            plan_id=decision.plan_id,
            manifest_digest=decision.manifest_digest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (AuthorizationError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/coding/sessions/{session_id}/reject", response_model=CodingSession)
async def reject_coding_session(
    session_id: str,
    decision: PlanDecisionRequest,
    runtime: RuntimeDependency,
    _access: CodingAccessDependency,
) -> CodingSession:
    try:
        return runtime.reject_coding(
            session_id,
            plan_id=decision.plan_id,
            manifest_digest=decision.manifest_digest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
