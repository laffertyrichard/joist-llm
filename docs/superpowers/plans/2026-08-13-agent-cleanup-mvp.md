# Cleanup Agent MVP — Implementation Plan

1. **Approval kernel (TDD):** immutable action/plan schemas, stable IDs/digests, approval
   ledger, exact-scope checks, mutation rejection.
2. **Safety adapters (TDD):** Git baseline/workspace protection and Hugging Face inventory,
   partial detection, active-model guard, exact-root deletion.
3. **Runtime (TDD):** event-backed checkpoint progression, execute/verify failure handling,
   completion report, atomic persistence.
4. **HTTP slice (TDD):** create/get/approve/reject/events endpoints while preserving all
   existing endpoints.
5. **Conversation UI:** static client driven only by session/events with roadmap, approval
   card, collapsed tool details, and technical drawer.
6. **Verification/docs:** targeted tests, non-network suite, ruff, FastAPI smoke, screenshot
   if browser tooling is available, final status/diff audit. Do not perform live deletion
   without a separately displayed exact plan and human approval.
