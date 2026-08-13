# Joist Coding Agent Phase 2 — Architecture

**Status:** implementation design for the second bounded agent-runtime vertical slice

**Workflow:** `Inspect → Plan → Approval → Edit → Run → Test → Diff → Verify → Complete`

## Reuse and boundaries

Phase 2 extends the existing `AgentRuntime`; it does not introduce a second agent product. Cleanup remains one workflow client and coding becomes another. Both workflows reuse `AgentEvent`, immutable canonical manifests, `ApprovalLedger`, `CommandRunner`, workspace canonicalization/fingerprints, JSON checkpoint persistence, FastAPI composition, model routing, and the conversation-first workspace UI.

The generic concepts are immutable plans/actions with canonical digests, event emission, approval records, exact-target policy checks, command results, persisted sessions, and fail-closed interruption recovery. Cleanup classification, model-cache inventory/removal, byte-recovery reporting, and cleanup verification remain cleanup-specific. Coding-specific concepts live in `agent/coding.py`: repository context, file edit operations, validation commands, correction cycles, diff evidence, and coding completion reports.

## Coding plan and model authority

`CodingPlan` is a frozen value containing plan ID/time, request summary, canonical workspace root, base Git state digest, intended behavior, exact `CodingAction` entries, validation commands, an initial-edit payload digest, a human-readable proposed patch, and a canonical SHA-256 manifest digest. The UI exposes the proposed patch before approval; changing initial edit content or ordering invalidates execution. Each action has a stable ID derived from action type, canonical target, and planning fingerprint. Editable targets are represented only by exact canonical paths and an explicit action type (`modify_file`, `create_file`, `delete_file`, or `rename_file`). Validation is argv-only and is part of the approved manifest.

The configured model may propose discovery terms, plans, edits, corrections, and a concise self-review through an injected `CodingAgent` interface. Tests use a scripted implementation. The runtime—not the model—canonicalizes targets, constructs the immutable plan, authorizes each edit, validates command policy, bounds retries, and decides whether completion is legal.

## Workspace intelligence

The existing `WorkspaceInspector` remains the source for root, branch, HEAD, tracked modifications, and untracked files. A focused intelligence adapter adds Git-aware tracked-file listing, secret-safe path/text search, and bounded file reads. Discovery is progressive and capped; it does not dump the repository or inspect secret-like paths. The coding baseline also fingerprints pre-existing dirty paths so later agent/test changes can be distinguished.

## HTTP trust boundary

Mutation-capable coding routes require a server-configured `JOIST_LLM_AGENT_APPROVAL_TOKEN` supplied in the `X-Joist-Agent-Token` header. They return 503 when coding mutation access is not explicitly enabled and 401 on mismatch. The static local workspace accepts the token in a password field and does not persist it. This prevents the existing all-interface HTTP service from turning an anonymous workspace-root request into a file mutation or command-execution capability.

## Approval, drift, and corrective edits

Approval binds plan ID, manifest digest, workspace root, and every exact action signature. No edit primitive is reachable before approval. Immediately before editing, the runtime rechecks branch, HEAD, status shape, every pre-existing dirty fingerprint (including secret-like paths without exposing their content to the model), ignored-path fingerprints, and approved target fingerprints. On the first edit of an existing target, its fingerprint must match the planning fingerprint. After each successful edit the session persists the new fingerprint; a corrective edit to the same authorized file compares against that last agent-produced fingerprint. This permits bounded iteration on approved files without line-by-line reapproval while preventing a newly discovered file from entering scope.

A pre-existing dirty target is not silently editable. Its action must explicitly disclose and allow that condition in the approved plan; otherwise execution stops. Pre-existing and agent-produced diffs are stored separately. Symlinks, root escapes, action-type mismatches, and unexpected drift fail closed.

## Editing and commands

The editing API is structured: exact `replace_text`, bounded `write_file`, and `create_file` operations (delete/rename remain available only when explicitly planned and are not required by the acceptance task). Every result records before/after fingerprints and a bounded unified diff. Shell strings are not accepted. The reused runner executes argv in the canonical workspace with timeout/cancellation. Only exact validation argv in the approved plan may run; destructive Git, package mutation, network-oriented tools, escaping executable/argument symlinks, and path escape arguments are rejected. Validation receives a scrubbed environment without Joist/provider credentials, trusted tool paths, disabled tool caches, and offline package-manager defaults.

## Correction bound, diff, and verification

Focused validation runs after edits. On failure the agent receives structured command output and may propose another operation batch. The runtime authorizes every operation against the same approved file actions and stops after three correction cycles. New target requests fail rather than expanding scope.

The explicit diff stage builds a final baseline-to-current diff (not intermediate edit history), compares branch/HEAD/status plus dirty and recursively ignored fingerprints with the baseline, verifies all agent-edited targets are approved, and rejects newly changed paths outside the manifest. The self-review is an evidence summary, not private reasoning. Final verification reruns the approved validations. Any failed command, unexpected scope, exhausted correction bound, or interrupted mutation prevents `COMPLETE`.

## Persistence

Coding sessions use the existing atomic JSON session store and structured event stream. State directories/files are forced to `0700`/`0600` and written with fsync plus atomic replacement. Completed edit identities and before/after fingerprints are saved after each action. Restart recovery maps `EDITING`, `RUNNING`, `TESTING`, `DIFF_REVIEW`, or `VERIFYING` to `FAILED`; it never repeats an edit or command automatically.

## UI

The existing single-page workspace remains the product surface. It selects cleanup or coding from the request, derives the appropriate roadmap from persisted events, renders a normal-language implementation plan in the existing approval card, and uses the same Terminal / Changes / Tests drawer for command output, diff, and verification evidence. No IDE, file browser, Git client, or new navigation system is added.

## Deliberate Phase 2 limitations

Validation commands execute local repository code and are therefore not an OS-level sandbox. Joist scrubs service secrets, constrains argv/paths, defaults package managers offline, checks repository state before every command, and fails on scope drift, but a malicious approved test can still access the local account or network through language APIs. A true read-only-host/no-network sandbox is a future security slice and was explicitly excluded from this phase. Corrective edits remain authorized at the approved file level rather than requiring approval for every line, matching the Phase 2 product contract; every corrective operation is still exact-target, fingerprint, retry-bound, persisted, and final-diff reviewed.

Screenshots:

- [Coding workspace and nine-step roadmap](images/joist-phase2-workspace.png)
- [Completed self-hosted status task](images/joist-phase2-complete.png)

## Self-review

- **No duplicate framework:** one runtime facade, one event vocabulary/store, one approval ledger, one tool runner, and one UI.
- **No unsafe model authority:** proposals are data; deterministic policy owns scope, drift, commands, retries, and completion.
- **No blanket shell approval:** exact argv validation commands only.
- **No premature abstraction:** cleanup models stay intact except for small shared authorization contracts.
- **No giant UI effort:** the Phase 1 static client is adapted, not redesigned.
- **No scope creep:** no commits/branches/PRs, dependency installation, plugins, indexing, or autonomous recovery.
