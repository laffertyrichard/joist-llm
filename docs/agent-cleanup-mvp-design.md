# Joist Cleanup Agent MVP — Architecture

**Status:** implementation design for the first agentic vertical slice  
**Scope:** local repository + Hugging Face/MLX cache inspection, exact-plan approval,
bounded execution, verification, and a conversation-first web surface.

## Existing seams

Joist is currently a FastAPI service. `main.py` owns HTTP composition, `Settings` owns
local provider/model configuration, `ModelRouter` identifies the active model IDs, and
providers already speak to Ollama/MLX through OpenAI-compatible APIs. There is no GUI,
session/checkpoint store, tool runtime, or cache manager to extend. The existing `/chat`
and model routing paths remain unchanged.

The repository already treats `~/.cache/huggingface/hub` as the MLX model cache in its
runbooks. The MVP will add one Hugging Face cache adapter rather than invent a second
cache location or download mechanism.

## Product slice

A cleanup session is a persisted state machine:

`IDLE → INSPECTING → ANALYZING → PLANNING → AWAITING_APPROVAL → EXECUTING → VERIFYING → COMPLETE`

`FAILED`, `CANCELLED`, and `REJECTED` are terminal alternatives. Structured events are
the source of truth for the conversation feed and checkpoint rail.

The deterministic inspector is intentionally conservative. It can propose only obvious,
evidence-backed generated/untracked repository artifacts and incomplete model caches.
Complete non-active models without sufficient role evidence are `UNKNOWN` and retained.
This is a safer first slice than allowing an LLM to manufacture deletion targets. A later
coding-agent slice can add model-assisted analysis behind the same plan boundary.

## Module boundaries

- `joist_llm.agent.models`: immutable cleanup actions/plans, session/checkpoint/event and
  report schemas. Canonical manifest digests bind approval to exact plan content.
- `joist_llm.agent.workspace`: secret-safe repository inventory and porcelain Git
  baseline. It records branch, tracked modifications, and untracked paths before planning.
- `joist_llm.agent.model_cache`: Hugging Face cache inventory using canonical
  `models--owner--repo` directories, partial-download detection, size/fingerprint, active
  model classification, and exact cache removal.
- `joist_llm.agent.policy`: approval ledger. Approval records plan ID + canonical digest;
  each destructive action is authorized again by stable action ID, canonical target, and
  immutable target fingerprint. Baseline user paths and active models are hard blocks.
- `joist_llm.agent.tools`: bounded subprocess runner plus exact-path filesystem deletion.
  No broad shell deletion or destructive Git command is exposed.
- `joist_llm.agent.verification`: injected verification boundary. The production verifier
  discovers this repository's pytest/ruff commands and records every result; tests use a
  fixture verifier.
- `joist_llm.agent.runtime`: orchestration and JSON session/event persistence. It alone
  advances checkpoints and executes a plan.
- `joist_llm.endpoints.agent`: thin HTTP adapter for start, inspect, approve, reject, and
  session/event retrieval.
- `joist_llm/static/agent.html`: no-build, conversation-first client with essential top
  bar, session sidebar, checkpoint rail, approval card, and Terminal/Changes/Tests drawer.

## Approval and execution contract

`CleanupPlan` and `CleanupAction` are frozen Pydantic values. An action ID is derived from
its domain, type, canonical target, and inspection fingerprint. A plan digest is SHA-256
of canonical JSON for the complete plan. The approval request must echo both plan ID and
digest shown to the user.

At execution, authorization is checked per action. The executor rejects:

1. missing/rejected approval;
2. any mutated plan digest;
3. action ID/target pairs absent from the approved manifest;
4. targets that changed since inspection;
5. pre-existing tracked modifications or untracked user paths;
6. the active model cache;
7. targets outside the workspace or configured HF cache root.

Discovering a new target never extends the ledger; it requires a supplemental plan.
Repository actions use exact paths only. Model actions call the cache adapter's exact
removal method only. No `rm -rf`, `git clean`, `git reset`, or broad staging is available.

## Inspection and classification

Repository inspection records the root/branch/status first, then scans bounded,
secret-safe paths. Source is never declared dead from text search alone. The first MVP
repository proposal is limited to untracked or ignored generated artifacts whose path and
suffix match conservative rules and that are not part of the baseline-protected user set.
Potential source/config/docs cleanup remains in retained opportunities as `UNKNOWN`.

Model inventory separates on-disk bytes from estimated runtime memory. It marks the
configured active model `KEEP`; complete models with a documented distinct role can be
`KEEP_SPECIALIST`; incomplete downloads are `REMOVE_CANDIDATE`; and all other models are
`UNKNOWN`. A complete model is never removed solely due to size or aggregate quality.
Runtime memory is reported as unknown unless trustworthy metadata exists; the system does
not equate disk bytes with unified-memory use.

## Persistence and interruption

Each transition and tool/action result is appended as structured JSON to a per-session
record through an atomic replace. Loading a session reconstructs roadmap and conversation
from persisted events. A process interruption during execution reloads as failed/interrupted
rather than falsely complete; completed action IDs remain recorded for a future explicit
resume design. V1 does not auto-resume destructive execution.

## Verification

Execution always enters `VERIFYING`, even if one action fails. Repository checks are
captured as structured command results; cache is rescanned; approved removals are checked;
retained/active models are checked; and final Git status is recorded. `COMPLETE` is legal
only when verification exists and every required check passed. Otherwise the session is
`FAILED` with an honest report.

## Self-review

- **Scope:** no generic IDE, arbitrary command UI, multi-agent system, workflow designer,
  scheduler, or graphical Git client.
- **Reuse:** existing FastAPI composition, `Settings`, router model IDs, and HF cache
  location are reused. Existing chat code is untouched.
- **Safety:** deterministic conservative candidates, immutable manifest digest, per-action
  authorization, canonical-root checks, fingerprints, baseline protection, and active-model
  checks do not rely on prompting.
- **Known trade-off:** without an existing GUI framework, a small static client is less
  elaborate than a desktop UI but proves the runtime/client/event architecture without
  adding a frontend toolchain.
- **Known trade-off:** cache deletion uses the local HF cache directory because no removal
  API exists in this repository. It is isolated behind an adapter so a future
  `huggingface_hub.scan_cache_dir/delete_revisions` integration can replace it.
