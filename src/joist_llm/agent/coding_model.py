from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from joist_llm.agent.coding_models import CodingActionType, EditKind, ImplementationReview, Risk
from joist_llm.agent.coding_workspace import (
    CodingWorkspaceContext,
    CodingWorkspaceIntelligence,
    FileExcerpt,
)
from joist_llm.providers.base import LLMProvider
from joist_llm.schemas import ChatMessage


class ProposedAction(BaseModel):
    model_config = ConfigDict(frozen=True)

    action_type: CodingActionType
    target: str
    reason: str
    evidence: tuple[str, ...] = ()
    expected_change: str
    risk: Risk = "low"
    allow_preexisting_user_change: bool = False


class ProposedValidation(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    command: tuple[str, ...]
    purpose: str
    timeout_seconds: float = 300


class ProposedEdit(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: str
    kind: EditKind
    old_text: str | None = None
    new_text: str | None = None
    content: str | None = None


class CodingProposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str
    intended_behavior: tuple[str, ...]
    actions: tuple[ProposedAction, ...]
    validation: tuple[ProposedValidation, ...]
    edits: tuple[ProposedEdit, ...]


class CorrectionProposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    diagnosis: str
    edits: tuple[ProposedEdit, ...] = ()
    cannot_correct: bool = False


class CodingAgent(Protocol):
    async def plan(self, request: str, context: CodingWorkspaceContext) -> CodingProposal: ...

    async def correct(
        self,
        request: str,
        failure: str,
        allowed_files: tuple[FileExcerpt, ...],
        cycle: int,
    ) -> CorrectionProposal: ...

    async def review(
        self,
        request: str,
        intended_behavior: tuple[str, ...],
        unified_diff: str,
        validation_summary: tuple[str, ...],
    ) -> ImplementationReview: ...


class ModelCodingAgent:
    """Uses Joist's configured provider; all returned actions remain policy proposals."""

    def __init__(self, provider: LLMProvider, model: str, *, max_tokens: int = 8192) -> None:
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens

    async def plan(self, request: str, context: CodingWorkspaceContext) -> CodingProposal:
        payload = {
            "request": request,
            "workspace": {
                "root": context.snapshot.root,
                "branch": context.snapshot.branch,
                "head": context.snapshot.head,
                "tracked_modifications": tuple(
                    path
                    for path in context.snapshot.tracked_modifications
                    if CodingWorkspaceIntelligence._safe_relative(Path(path))
                ),
                "untracked_files": tuple(
                    path
                    for path in context.snapshot.untracked_files
                    if CodingWorkspaceIntelligence._safe_relative(Path(path))
                ),
            },
            "repository_files": context.repository_files,
            "file_excerpts": [item.model_dump(mode="json") for item in context.excerpts],
        }
        result = await self.provider.complete(
            messages=[
                ChatMessage(role="system", content=_PLAN_SYSTEM_PROMPT),
                ChatMessage(role="user", content=json.dumps(payload)),
            ],
            model=self.model,
            temperature=0.1,
            json_mode=True,
            max_tokens=self.max_tokens,
        )
        return CodingProposal.model_validate(_parse_json(result.content))

    async def correct(
        self,
        request: str,
        failure: str,
        allowed_files: tuple[FileExcerpt, ...],
        cycle: int,
    ) -> CorrectionProposal:
        result = await self.provider.complete(
            messages=[
                ChatMessage(role="system", content=_CORRECTION_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=json.dumps(
                        {
                            "request": request,
                            "cycle": cycle,
                            "failure": failure[-20_000:],
                            "allowed_files": [
                                item.model_dump(mode="json") for item in allowed_files
                            ],
                        }
                    ),
                ),
            ],
            model=self.model,
            temperature=0.1,
            json_mode=True,
            max_tokens=self.max_tokens,
        )
        return CorrectionProposal.model_validate(_parse_json(result.content))

    async def review(
        self,
        request: str,
        intended_behavior: tuple[str, ...],
        unified_diff: str,
        validation_summary: tuple[str, ...],
    ) -> ImplementationReview:
        result = await self.provider.complete(
            messages=[
                ChatMessage(role="system", content=_REVIEW_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=json.dumps(
                        {
                            "request": request,
                            "intended_behavior": intended_behavior,
                            "diff": unified_diff[-40_000:],
                            "validation": validation_summary,
                        }
                    ),
                ),
            ],
            model=self.model,
            temperature=0.0,
            json_mode=True,
            max_tokens=min(self.max_tokens, 2048),
        )
        return ImplementationReview.model_validate(_parse_json(result.content))


def _parse_json(content: str) -> dict:
    value = content.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0]
        value = value.removeprefix("json\n")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise TypeError("coding model response must be a JSON object")
    return parsed


_PLAN_SYSTEM_PROMPT = """You are Joist's coding planner. Use only the supplied repository evidence. Return one JSON object matching this shape:
{"summary": str, "intended_behavior": [str], "actions": [{"action_type": "modify_file|create_file|delete_file|rename_file", "target": "repository-relative path", "reason": str, "evidence": [str], "expected_change": str, "risk": "low|medium|high", "allow_preexisting_user_change": bool}], "validation": [{"name": str, "command": [argv strings], "purpose": str, "timeout_seconds": number}], "edits": [{"target": "same repository-relative approved path", "kind": "replace_text|write_file|create_file|delete_file", "old_text": str|null, "new_text": str|null, "content": str|null}]}.
Plan the smallest implementation. Inspect tests before implementation using supplied excerpts. Every edit target must have one matching action. Commands must be local argv, focused, non-destructive, and use existing dependencies. Never add an unrequested dependency. For dirty files, set allow_preexisting_user_change true only when necessary and disclose that evidence. Do not include markdown or reasoning outside JSON."""

_CORRECTION_SYSTEM_PROMPT = """Diagnose one failed coding validation within a closed approved file scope. Return JSON: {"diagnosis": str, "edits": [{"target": str, "kind": "replace_text|write_file|create_file|delete_file", "old_text": str|null, "new_text": str|null, "content": str|null}], "cannot_correct": bool}. Use only allowed_files. Never request another target or command. Set cannot_correct when the fix requires new scope. No markdown or hidden reasoning."""

_REVIEW_SYSTEM_PROMPT = """Review a completed bounded implementation using only its requested behavior, diff, and validation evidence. Return JSON matching {"requested_behavior": [str], "scope_checks": [str], "quality_checks": [str], "concerns": [str], "passed": bool}. This is a concise outcome/evidence summary, not chain-of-thought. Fail if evidence is insufficient, scope is unexpected, or debug/temporary code is visible."""
