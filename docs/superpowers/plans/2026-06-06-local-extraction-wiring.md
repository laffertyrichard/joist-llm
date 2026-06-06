# Local Bid-Extraction Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the local-MLX bid extractor into the Joist suite's interactive upload path — env-gated, live behind human review, with Sonnet escalation and automatic Claude fallback — and stand up the two host-side MLX services it calls.

**Architecture:** Approach A from the spec. The suite gets a `LocalMLXClient` that is a drop-in for `ClaudeClient` (same `send_message`), selected by a tier factory keyed on `BID_EXTRACTION_BACKEND`. `extract_from_text` runs local-primary → escalate to Sonnet on gate-fail/amount-mismatch → auto-fallback to Claude on transport error. `TextExtractor` calls an olmOCR host-sidecar when pdfplumber text is thin. The MLX heavy-lifting (olmOCR sidecar + LLM server) runs host-side from `joist-llm`; containers reach it via `host.docker.internal`.

**Tech Stack:** Python 3, pytest (per-service `tests/`, lazy imports, async), httpx, FastAPI (olmOCR sidecar), mlx-vlm + mlx-lm (host), Docker Compose.

**Spec:** `docs/superpowers/specs/2026-06-06-local-extraction-wiring-design.md`

**Two repos:**
- `JOIST = /Users/mccully/projects/joist-llm`
- `SUITE = /Users/mccully/projects/mccully-construction-suite-test` (a test repo — OK to edit)

**Branching:** create `feat/local-extraction-host-services` in JOIST and `feat/local-extraction-wiring` in SUITE before starting. Each task notes its repo.

---

## File Structure

| Repo | File | Responsibility |
|---|---|---|
| JOIST | `scripts/olmocr_sidecar.py` | FastAPI: `POST /ocr` PDF→markdown via `transcribe_doc`; `GET /health` |
| JOIST | `tests/test_olmocr_sidecar.py` | sidecar route unit test (blank-PDF fixture) |
| JOIST | `scripts/local_extraction_services.sh` | launch olmOCR sidecar + mlx_lm LLM server; readiness |
| SUITE | `shared-libraries/utilities/local_mlx_client.py` | `LocalMLXClient` (HTTP, `send_message`) + `VENDOR_ATTRIBUTION_RULE` |
| SUITE | `shared-libraries/tests/test_local_mlx_client.py` | client unit tests (mocked httpx) |
| SUITE | `shared-libraries/utilities/llm_extraction.py` | `get_extraction_client(tier)` factory + backend-aware `extract_from_text` |
| SUITE | `shared-libraries/tests/test_llm_extraction.py` | extend: factory + branch tests |
| SUITE | `bid-tracking/src/extraction/text_extractor.py` | olmOCR-sidecar branch in `_extract_from_pdf` |
| SUITE | `bid-tracking/tests/test_text_extractor_olmocr.py` | olmOCR branch tests (mocked sidecar) |
| SUITE | `web-application/src/routes/bid_tracking_proxy.py` | pass `filename_amount`/`filename_vendor` hints |
| SUITE | `docker-compose.yml` | `extra_hosts` + env vars on web-application + bid-tracking |

Interface contract (used across tasks): `LocalMLXClient.send_message(messages, system_prompt, max_tokens=16384, feature_name="unknown", *, eviction_meta=None) -> str` — identical to `ClaudeClient.send_message`.

---

## Task 1 [JOIST]: olmOCR sidecar service

**Files:**
- Create: `scripts/olmocr_sidecar.py`
- Test: `tests/test_olmocr_sidecar.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_olmocr_sidecar.py
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from scripts.olmocr_sidecar import app, ocr_pdf_bytes


def _blank_pdf() -> bytes:
    import io
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_health():
    c = TestClient(app)
    assert c.get("/health").status_code == 200


def test_ocr_pdf_bytes_returns_markdown(monkeypatch):
    # stub the heavy transcribe call so the test needs no model
    import scripts.olmocr_sidecar as mod

    monkeypatch.setattr(mod, "_transcribe", lambda pdf_path, model, max_pages: "# OCR\nTotal $5.00")
    md = ocr_pdf_bytes(_blank_pdf(), model="m", max_pages=8)
    assert "Total $5.00" in md
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/mccully/projects/joist-llm && python3 -m pytest tests/test_olmocr_sidecar.py -q`
Expected: FAIL (ModuleNotFoundError: scripts.olmocr_sidecar)

- [ ] **Step 3: Implement**

```python
# scripts/olmocr_sidecar.py
"""olmOCR host sidecar — POST /ocr (PDF bytes -> markdown) for the Joist suite's
TextExtractor. Runs on the Mac host (MLX/Metal); the Linux containers reach it via
host.docker.internal. Reuses benchmarks/run_ocr_mlx.transcribe_doc."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.run_ocr_mlx import transcribe_doc  # noqa: E402
from benchmarks.run_benchmarks import load_prompt  # noqa: E402

DEFAULT_MODEL = os.getenv("OLMOCR_MODEL", "mlx-community/olmOCR-7B-0725-8bit")
MAX_PAGES = int(os.getenv("OLMOCR_MAX_PAGES", "8"))

app = FastAPI()


def _transcribe(pdf_path: Path, model: str, max_pages: int) -> str:
    md, _cells = transcribe_doc(
        model, pdf_path, load_prompt("ocr_extract"),
        dpi=200, max_side=2048, max_pages=max_pages, timeout_s=300,
    )
    return md


def ocr_pdf_bytes(pdf_bytes: bytes, *, model: str, max_pages: int) -> str:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "in.pdf"
        p.write_bytes(pdf_bytes)
        return _transcribe(p, model, max_pages)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": DEFAULT_MODEL}


@app.post("/ocr")
async def ocr(file: UploadFile) -> JSONResponse:
    data = await file.read()
    try:
        md = ocr_pdf_bytes(data, model=DEFAULT_MODEL, max_pages=MAX_PAGES)
        return JSONResponse({"markdown": md, "model": DEFAULT_MODEL})
    except Exception as e:  # noqa: BLE001 — surface as 500 so the caller falls back
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/mccully/projects/joist-llm && python3 -m pytest tests/test_olmocr_sidecar.py -q`
Expected: PASS (2 passed). If `fastapi`/`httpx` TestClient missing, `pip install fastapi` in the joist-llm env first (httpx already present).

- [ ] **Step 5: Commit**

```bash
cd /Users/mccully/projects/joist-llm
git add scripts/olmocr_sidecar.py tests/test_olmocr_sidecar.py
git commit -m "feat(ocr): olmOCR host sidecar (POST /ocr PDF->markdown)"
```
End commit body: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`

---

## Task 2 [JOIST]: host-services launch script

**Files:**
- Create: `scripts/local_extraction_services.sh`

This is operational glue (no unit test); verify by running it.

- [ ] **Step 1: Write the script**

```bash
#!/usr/bin/env bash
# Launch the two host-side services the Joist pilot calls:
#   - olmOCR sidecar (FastAPI) on OLMOCR_PORT
#   - local LLM (mlx_lm.server via the no-MPI wrapper) on LLM_PORT
# Both bind 127.0.0.1; Docker reaches them via host.docker.internal.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLMOCR_PORT="${OLMOCR_PORT:-7200}"
LLM_PORT="${LLM_PORT:-7100}"
LLM_MODEL="${LOCAL_LLM_MODEL:-mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit}"
MLX_LM_PY="${HOME}/.local/share/uv/tools/mlx-lm/bin/python"
SIDECAR_PY="${MLX_VLM_PYTHON:-${HOME}/.local/share/uv/tools/mlx-vlm/bin/python}"
LOG_DIR="${HOME}/.local/state/joist-local"; mkdir -p "$LOG_DIR"

echo "starting olmOCR sidecar on :${OLMOCR_PORT}"
nohup "$SIDECAR_PY" -m uvicorn scripts.olmocr_sidecar:app \
  --host 127.0.0.1 --port "$OLMOCR_PORT" --app-dir "$REPO" \
  >"$LOG_DIR/olmocr.log" 2>&1 &

echo "starting LLM server (${LLM_MODEL}) on :${LLM_PORT}"
nohup "$MLX_LM_PY" "$REPO/benchmarks/_mlx_server_no_mpi.py" \
  --model "$LLM_MODEL" --port "$LLM_PORT" --host 127.0.0.1 \
  --trust-remote-code --log-level WARNING \
  >"$LOG_DIR/llm.log" 2>&1 &

echo "waiting for readiness..."
for url in "http://127.0.0.1:${OLMOCR_PORT}/health" "http://127.0.0.1:${LLM_PORT}/v1/models"; do
  for i in $(seq 1 100); do curl -sf "$url" >/dev/null 2>&1 && { echo "ready: $url"; break; }; sleep 3; done
done
echo "done. logs in $LOG_DIR"
```

- [ ] **Step 2: Make executable + smoke (manual)**

```bash
cd /Users/mccully/projects/joist-llm && chmod +x scripts/local_extraction_services.sh
# manual: ./scripts/local_extraction_services.sh  then  curl localhost:7200/health
```
Expected (when run with models available): both readiness URLs report ready. Note: requires `uvicorn` + `fastapi` in the mlx-vlm tool env (`uv tool install` extra or a venv) — document in the script header if a different launcher is needed.

- [ ] **Step 3: Commit**

```bash
cd /Users/mccully/projects/joist-llm
git add scripts/local_extraction_services.sh
git commit -m "feat(ops): launch script for olmOCR sidecar + local LLM server"
```

---

## Task 3 [SUITE]: LocalMLXClient

**Files:**
- Create: `shared-libraries/utilities/local_mlx_client.py`
- Test: `shared-libraries/tests/test_local_mlx_client.py`

- [ ] **Step 1: Write the failing test**

```python
# shared-libraries/tests/test_local_mlx_client.py
import asyncio

import pytest


class _FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status
    def json(self):
        return self._p
    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_send_message_posts_and_returns_text(monkeypatch):
    from utilities.local_mlx_client import LocalMLXClient

    captured = {}
    async def fake_post(self, url, json, timeout):
        captured["url"], captured["json"] = url, json
        return _FakeResp({"choices": [{"message": {"content": '{"trade": "tile"}'},
                                       "finish_reason": "stop"}]})
    monkeypatch.setattr("httpx.AsyncClient.post", fake_post)

    c = LocalMLXClient(base_url="http://host.docker.internal:7100/v1",
                       model="m", no_think=False)
    out = asyncio.run(c.send_message(
        messages=[{"role": "user", "content": "hi"}],
        system_prompt="SYS", max_tokens=4096, feature_name="bid_extraction"))
    assert out == '{"trade": "tile"}'
    # system prompt carries the vendor rule; messages prepend the system
    assert captured["json"]["messages"][0]["role"] == "system"
    assert "SUBCONTRACTOR" in captured["json"]["messages"][0]["content"]
    assert captured["json"]["temperature"] == 0.0


def test_no_think_adds_chat_template_kwargs(monkeypatch):
    from utilities.local_mlx_client import LocalMLXClient
    captured = {}
    async def fake_post(self, url, json, timeout):
        captured["json"] = json
        return _FakeResp({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
    monkeypatch.setattr("httpx.AsyncClient.post", fake_post)
    c = LocalMLXClient(base_url="u", model="m", no_think=True)
    asyncio.run(c.send_message(messages=[{"role": "user", "content": "x"}], system_prompt="S"))
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_transport_error_raises(monkeypatch):
    from utilities.local_mlx_client import LocalMLXClient
    async def boom(self, url, json, timeout):
        raise RuntimeError("conn refused")
    monkeypatch.setattr("httpx.AsyncClient.post", boom)
    c = LocalMLXClient(base_url="u", model="m")
    with pytest.raises(Exception):
        asyncio.run(c.send_message(messages=[{"role": "user", "content": "x"}], system_prompt="S"))
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_local_mlx_client.py -q`
Expected: FAIL (ModuleNotFoundError: utilities.local_mlx_client)

- [ ] **Step 3: Implement**

```python
# shared-libraries/utilities/local_mlx_client.py
"""Local MLX extraction client — a drop-in for ClaudeClient that talks to the
host-side OpenAI-compatible MLX server (reached via host.docker.internal). Used
by BidExtractionService when BID_EXTRACTION_BACKEND=local. Raises on any transport
failure so the service layer can fall back to Claude."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

# Proposed prompt fix validated in the rich-field eval (vendor 6-7 -> 9/10):
# local models otherwise attribute vendor_name to the GC/customer.
VENDOR_ATTRIBUTION_RULE = (
    "\n\nVENDOR ATTRIBUTION (critical): `vendor_name` is the SUBCONTRACTOR/company that "
    "ISSUED this bid — never the general contractor or the customer it is addressed to. "
    "The GC/customer here is \"McCully Construction\" (project \"Dickmann\"/\"Dickman\") — "
    "never return those. The bidder is in the letterhead/header/\"From\"/\"Remit to\", not "
    "the \"Bill To\"/\"Sold To\"/\"Customer\" field. If only the GC/customer is present, "
    "return null."
)


class LocalMLXClient:
    """Mirror of ClaudeClient.send_message over an OpenAI-compatible MLX server."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 no_think: Optional[bool] = None, timeout_s: Optional[int] = None):
        self.base_url = (base_url or os.getenv("LOCAL_LLM_URL", "")).rstrip("/")
        self.model = model or os.getenv("LOCAL_LLM_MODEL", "")
        self.no_think = (
            no_think if no_think is not None
            else os.getenv("LOCAL_LLM_NO_THINK", "false").lower() == "true"
        )
        self.timeout_s = timeout_s or int(os.getenv("LOCAL_LLM_TIMEOUT_S", "120"))

    async def send_message(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        max_tokens: int = 16384,
        feature_name: str = "unknown",
        *,
        eviction_meta: Optional[dict[str, Any]] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt + VENDOR_ATTRIBUTION_RULE},
                *messages,
            ],
        }
        if self.no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        async with httpx.AsyncClient() as client:
            r = await client.post(
                f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout_s
            )
            r.raise_for_status()
            data = r.json()
        content = data["choices"][0]["message"].get("content") or ""
        if not content.strip():
            raise RuntimeError("local LLM returned empty content")
        return content
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_local_mlx_client.py -q`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit (in SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add shared-libraries/utilities/local_mlx_client.py shared-libraries/tests/test_local_mlx_client.py
git commit -m "feat(extraction): LocalMLXClient drop-in for ClaudeClient"
```

---

## Task 4 [SUITE]: tier factory

**Files:**
- Modify: `shared-libraries/utilities/llm_extraction.py` (add factory near the top, after the model constants at lines 27-28)
- Test: `shared-libraries/tests/test_llm_extraction.py` (append)

- [ ] **Step 1: Write the failing test (append to test_llm_extraction.py)**

```python
def test_get_extraction_client_tiers(monkeypatch):
    from utilities.llm_extraction import get_extraction_client
    from utilities.local_mlx_client import LocalMLXClient
    from utilities.claude_client import ClaudeClient

    # backend=local: primary is local; escalation/fallback always Claude
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_LLM_URL", "http://host.docker.internal:7100/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "m")
    assert isinstance(get_extraction_client("primary"), LocalMLXClient)
    assert isinstance(get_extraction_client("escalation"), ClaudeClient)
    assert isinstance(get_extraction_client("fallback"), ClaudeClient)

    # backend=claude: primary is Claude too
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "claude")
    assert isinstance(get_extraction_client("primary"), ClaudeClient)
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_llm_extraction.py::test_get_extraction_client_tiers -q`
Expected: FAIL (ImportError: get_extraction_client)

- [ ] **Step 3: Implement (add to llm_extraction.py after line 28)**

```python
import os  # add to the existing imports if not present


def get_extraction_client(tier: str):
    """Return the client for a tier. primary -> LocalMLXClient when
    BID_EXTRACTION_BACKEND=local, else Claude(haiku). escalation -> Claude(sonnet)
    (cloud last resort). fallback -> Claude(haiku) (local transport failure only).
    Escalation and fallback are always cloud, regardless of backend."""
    from utilities.claude_client import ClaudeClient

    backend = os.getenv("BID_EXTRACTION_BACKEND", "claude").lower()
    if tier == "primary" and backend == "local":
        from utilities.local_mlx_client import LocalMLXClient
        return LocalMLXClient()
    if tier == "escalation":
        return ClaudeClient(model=SONNET_MODEL)
    return ClaudeClient(model=HAIKU_MODEL)  # primary(claude) + fallback
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_llm_extraction.py::test_get_extraction_client_tiers -q`
Expected: PASS

- [ ] **Step 5: Commit (SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add shared-libraries/utilities/llm_extraction.py shared-libraries/tests/test_llm_extraction.py
git commit -m "feat(extraction): tier factory for local/cloud backend selection"
```

---

## Task 5 [SUITE]: backend-aware extract_from_text

**Files:**
- Modify: `shared-libraries/utilities/llm_extraction.py` (`BidExtractionService.extract_from_text`)
- Test: `shared-libraries/tests/test_llm_extraction.py` (append)

This adds the local-primary → escalate/fallback orchestration. The existing Claude
haiku→sonnet path is preserved when `backend != local`.

- [ ] **Step 1: Write the failing tests (append)**

```python
import asyncio


class _StubClient:
    def __init__(self, text=None, exc=None):
        self.text, self.exc = text, exc
    async def send_message(self, messages, system_prompt, max_tokens=16384,
                           feature_name="unknown", *, eviction_meta=None):
        if self.exc:
            raise self.exc
        return self.text


def _svc():
    from utilities.llm_extraction import BidExtractionService
    return BidExtractionService(claude_client=_StubClient(text="{}"))


def test_local_success_sets_model_used_local(monkeypatch):
    import utilities.llm_extraction as m
    good = '{"trade": "tile", "total_amount": 5000.0, "line_items": []}'
    monkeypatch.setattr(m, "get_extraction_client",
                        lambda tier: _StubClient(text=good) if tier == "primary"
                        else _StubClient(text=good))
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "local")
    out = asyncio.run(_svc().extract_from_text("Tile bid $5,000", filename_amount=5000.0))
    assert out["success"] is True
    assert out["model_used"] == "local"


def test_amount_mismatch_escalates_to_sonnet(monkeypatch):
    import utilities.llm_extraction as m
    local = '{"trade": "tile", "total_amount": 4000.0, "line_items": []}'  # != filename 5000
    sonnet = '{"trade": "tile", "total_amount": 5000.0, "line_items": []}'
    def fake(tier):
        return _StubClient(text=local) if tier == "primary" else _StubClient(text=sonnet)
    monkeypatch.setattr(m, "get_extraction_client", fake)
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "local")
    out = asyncio.run(_svc().extract_from_text("Tile bid $5,000", filename_amount=5000.0))
    assert out["model_used"] == "sonnet"
    assert out["data"]["total_amount"] == 5000.0


def test_gate_fail_escalates_to_sonnet(monkeypatch):
    import utilities.llm_extraction as m
    bad = "not json"
    sonnet = '{"trade": "tile", "total_amount": 5000.0, "line_items": []}'
    monkeypatch.setattr(m, "get_extraction_client",
                        lambda tier: _StubClient(text=bad) if tier == "primary"
                        else _StubClient(text=sonnet))
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "local")
    out = asyncio.run(_svc().extract_from_text("Tile bid", filename_amount=None))
    assert out["model_used"] == "sonnet"


def test_local_transport_error_falls_back_to_claude(monkeypatch):
    import utilities.llm_extraction as m
    sonnet_or_haiku = '{"trade": "tile", "total_amount": 5000.0, "line_items": []}'
    def fake(tier):
        if tier == "primary":
            return _StubClient(exc=RuntimeError("conn refused"))
        return _StubClient(text=sonnet_or_haiku)
    monkeypatch.setattr(m, "get_extraction_client", fake)
    monkeypatch.setenv("BID_EXTRACTION_BACKEND", "local")
    out = asyncio.run(_svc().extract_from_text("Tile bid", filename_amount=None))
    assert out["model_used"] == "claude-fallback"
    assert out["success"] is True
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_llm_extraction.py -k "local or escalat or fallback" -q`
Expected: FAIL (extract_from_text has no `filename_amount` / `model_used` semantics yet)

- [ ] **Step 3: Implement — replace `extract_from_text` with the backend-aware version**

Replace the body of `extract_from_text` (currently `llm_extraction.py:70-186`) with:

```python
    @staticmethod
    def _amount_matches(extracted, filename_amount, tol=1.0) -> bool:
        return (
            filename_amount is not None
            and isinstance(extracted, (int, float))
            and abs(extracted - filename_amount) <= tol
        )

    async def extract_from_text(
        self,
        document_text: str,
        vendor_hint: str = None,
        project_hint: str = None,
        model: str = "haiku",
        filename_amount: float = None,
        filename_vendor: str = None,
    ) -> Dict[str, Any]:
        if not document_text or not document_text.strip():
            return {"success": False, "error": "No text to extract from", "data": None}

        cleaned_text = self._truncate_terms_and_conditions(document_text)
        user_prompt = build_extraction_prompt(
            cleaned_text, vendor_hint or filename_vendor, project_hint
        )
        messages: List[Dict[str, str]] = []
        for ex in BID_EXTRACTION_EXAMPLES:
            messages.append({"role": "user", "content": ex["input"]})
            messages.append({"role": "assistant", "content": json.dumps(ex["output"])})
        messages.append({"role": "user", "content": user_prompt})

        backend = os.getenv("BID_EXTRACTION_BACKEND", "claude").lower()

        if backend == "local" and model == "haiku":
            # local primary
            try:
                client = get_extraction_client("primary")
                response = await client.send_message(
                    messages=messages,
                    system_prompt=BID_EXTRACTION_SYSTEM_PROMPT,
                    max_tokens=8192,
                    feature_name="bid_extraction",
                )
            except Exception as e:
                logger.warning(f"local extraction failed; falling back to Claude: {e}")
                return await self._extract_with_claude(
                    messages, get_extraction_client("fallback"), "claude-fallback"
                )
            parsed = ClaudeClient._try_parse_json(response, "bid_extraction")
            ok = parsed is not None and "trade" in parsed and "total_amount" in parsed
            amount_ok = filename_amount is None or self._amount_matches(
                (parsed or {}).get("total_amount"), filename_amount
            )
            if ok and amount_ok:
                return {
                    "success": True,
                    "data": self._ensure_trade_allocations(parsed),
                    "model_used": "local",
                }
            logger.info("local extraction escalating to Sonnet (gate/amount)")
            return await self._extract_with_claude(
                messages, get_extraction_client("escalation"), "sonnet"
            )

        # cloud path (existing behavior): haiku default, sonnet on retry
        model_id = SONNET_MODEL if model == "sonnet" else HAIKU_MODEL
        client = ClaudeClient(api_key=self.claude.api_key, model=model_id)
        return await self._extract_with_claude(
            messages, client, "sonnet" if model == "sonnet" else "haiku",
            allow_haiku_retry=(model == "haiku"),
            retry_args=(document_text, vendor_hint, project_hint, filename_amount, filename_vendor),
        )

    async def _extract_with_claude(
        self, messages, client, model_used,
        allow_haiku_retry=False, retry_args=None,
    ) -> Dict[str, Any]:
        try:
            response = await client.send_message(
                messages=messages, system_prompt=BID_EXTRACTION_SYSTEM_PROMPT,
                max_tokens=8192, feature_name="bid_extraction",
            )
            parsed = ClaudeClient._try_parse_json(response, "bid_extraction")
            if parsed is None or "trade" not in parsed or "total_amount" not in parsed:
                if allow_haiku_retry:
                    dt, vh, ph, fa, fv = retry_args
                    return await self.extract_from_text(dt, vh, ph, "sonnet", fa, fv)
                return {"success": False, "error": "missing required fields",
                        "data": parsed, "model_used": model_used}
            return {"success": True, "data": self._ensure_trade_allocations(parsed),
                    "model_used": model_used}
        except Exception as e:
            logger.error(f"Claude extraction failed: {e}")
            return {"success": False, "error": str(e), "data": None, "model_used": model_used}
```

Add `import os` and ensure `get_extraction_client`, `BID_EXTRACTION_SYSTEM_PROMPT`,
`BID_EXTRACTION_EXAMPLES`, `build_extraction_prompt` are imported (the prompts import at
lines 18-22 already provides the latter three).

- [ ] **Step 4: Run to verify all pass (incl. the existing suite tests — no regression)**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/shared-libraries && python -m pytest tests/test_llm_extraction.py -q`
Expected: all pass (the 4 new branch tests + the pre-existing ones).

- [ ] **Step 5: Commit (SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add shared-libraries/utilities/llm_extraction.py shared-libraries/tests/test_llm_extraction.py
git commit -m "feat(extraction): backend-aware extract_from_text (local->sonnet->fallback)"
```

---

## Task 6 [SUITE]: olmOCR branch in TextExtractor

**Files:**
- Modify: `bid-tracking/src/extraction/text_extractor.py` (`_extract_from_pdf`, around lines 50-89)
- Test: `bid-tracking/tests/test_text_extractor_olmocr.py`

- [ ] **Step 1: Write the failing test**

```python
# bid-tracking/tests/test_text_extractor_olmocr.py
from __future__ import annotations

import io

import pypdfium2 as pdfium

from extraction.text_extractor import TextExtractor


def _blank_pdf() -> bytes:
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    buf = io.BytesIO(); doc.save(buf); doc.close()
    return buf.getvalue()


def test_thin_pdf_uses_olmocr_when_configured(monkeypatch):
    monkeypatch.setenv("OLMOCR_URL", "http://host.docker.internal:7200")
    monkeypatch.setattr(TextExtractor, "_olmocr", lambda self, b: "# OCR\nTotal $9.00")
    out = TextExtractor().extract(_blank_pdf(), ".pdf")
    assert "Total $9.00" in out["text"]
    assert out["method"] == "olmocr"


def test_olmocr_failure_falls_back(monkeypatch):
    monkeypatch.setenv("OLMOCR_URL", "http://host.docker.internal:7200")
    def boom(self, b):
        raise RuntimeError("sidecar down")
    monkeypatch.setattr(TextExtractor, "_olmocr", boom)
    out = TextExtractor().extract(_blank_pdf(), ".pdf")
    # falls back to the existing pdfplumber/tesseract path — no crash, method not olmocr
    assert out["method"] != "olmocr"
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/bid-tracking && python -m pytest tests/test_text_extractor_olmocr.py -q`
Expected: FAIL (`_olmocr` does not exist / method not olmocr)

- [ ] **Step 3: Implement — add the olmOCR branch**

In `text_extractor.py`, add `import os` and `import httpx` at the top, add the `_olmocr`
method, and in `_extract_from_pdf` insert the olmOCR attempt where the per-page tesseract
fallback decision is made. Replace the `_extract_from_pdf` body's page loop preamble so that
**before** the pdfplumber loop, if `OLMOCR_URL` is set, it first checks whether the doc needs
OCR (any page < 50 chars) and if so calls the sidecar:

```python
    def _olmocr(self, file_bytes: bytes) -> str:
        """POST the PDF to the host olmOCR sidecar; return its markdown. Raises on failure."""
        url = os.getenv("OLMOCR_URL", "").rstrip("/")
        timeout = int(os.getenv("OLMOCR_TIMEOUT_S", "300"))
        r = httpx.post(f"{url}/ocr", files={"file": ("doc.pdf", file_bytes, "application/pdf")},
                       timeout=timeout)
        r.raise_for_status()
        md = r.json().get("markdown", "")
        if not md.strip():
            raise RuntimeError("olmOCR returned empty markdown")
        return md

    def _pdf_needs_ocr(self, file_bytes: bytes) -> bool:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return any(len((p.extract_text() or "").strip()) < 50 for p in pdf.pages)
```

Then at the **start** of `_extract_from_pdf(self, file_bytes)`, before the existing
pdfplumber logic:

```python
        if os.getenv("OLMOCR_URL") and self._pdf_needs_ocr(file_bytes):
            try:
                md = self._olmocr(file_bytes)
                return {"text": md, "method": "olmocr", "confidence": 0.9}
            except Exception as exc:
                self._log_recoverable_extraction_failure("olmocr", exc)
                # fall through to the existing pdfplumber + tesseract path
```

(The existing pdfplumber/tesseract code below is unchanged and serves as the fallback.)

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/bid-tracking && python -m pytest tests/test_text_extractor_olmocr.py -q`
Expected: PASS (2 passed). Also run the existing extractor tests if present: `python -m pytest tests/ -k text_extract -q`.

- [ ] **Step 5: Commit (SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add bid-tracking/src/extraction/text_extractor.py bid-tracking/tests/test_text_extractor_olmocr.py
git commit -m "feat(extraction): olmOCR sidecar branch in TextExtractor (tesseract fallback)"
```

---

## Task 7 [SUITE]: route passes filename hints

**Files:**
- Modify: `web-application/src/routes/bid_tracking_proxy.py` (the `/api/bids/upload` call at line ~751)

- [ ] **Step 1: Add the hints to the extract call**

At the `service.extract_from_text(...)` call in `upload_bid` (line ~751), pass the filename
amount + vendor that `filename_fields` already holds:

```python
        result = await service.extract_from_text(
            document_text=raw_text,
            vendor_hint=vendor_hint,
            project_hint=project_hint,
            model="haiku",
            filename_amount=filename_fields.get("total_amount"),
            filename_vendor=filename_fields.get("vendor_name"),
        )
```

(`filename_fields` is built earlier in the route and already has `total_amount` and
`vendor_name`; see lines ~685-705. The `/api/bids/reextract` call at line ~797 is the
manual Sonnet path — leave it unchanged.)

- [ ] **Step 2: Verify nothing breaks**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test/web-application && python -m pytest tests/ -k "bid" -q`
Expected: existing bid route tests still pass (the new kwargs are optional with defaults).

- [ ] **Step 3: Commit (SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add web-application/src/routes/bid_tracking_proxy.py
git commit -m "feat(extraction): pass filename amount/vendor hints to extraction"
```

---

## Task 8 [SUITE]: Docker config (host reachability + env)

**Files:**
- Modify: `docker-compose.yml` (the `web-application` and `bid-tracking` services)

Config wiring — verify by inspection + a compose-config parse (no unit test).

- [ ] **Step 1: Add extra_hosts + env to both services**

Under `web-application:` and `bid-tracking:` add:

```yaml
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      # ... existing env preserved ...
      - BID_EXTRACTION_BACKEND=${BID_EXTRACTION_BACKEND:-claude}
      - LOCAL_LLM_URL=${LOCAL_LLM_URL:-http://host.docker.internal:7100/v1}
      - LOCAL_LLM_MODEL=${LOCAL_LLM_MODEL:-mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit}
      - LOCAL_LLM_NO_THINK=${LOCAL_LLM_NO_THINK:-false}
      - LOCAL_LLM_TIMEOUT_S=${LOCAL_LLM_TIMEOUT_S:-120}
      - OLMOCR_URL=${OLMOCR_URL:-}
```

(Default `BID_EXTRACTION_BACKEND=claude` and `OLMOCR_URL=` empty → pilot OFF, zero behavior
change until set. `bid-tracking` only needs `OLMOCR_URL` + extra_hosts; `web-application`
needs the `LOCAL_LLM_*` set — but setting all on both is harmless and simpler.)

- [ ] **Step 2: Verify compose parses**

Run: `cd /Users/mccully/projects/mccully-construction-suite-test && docker compose config >/dev/null && echo OK`
Expected: `OK` (no YAML/interpolation errors).

- [ ] **Step 3: Commit (SUITE)**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
git add docker-compose.yml
git commit -m "feat(ops): host.docker.internal + local-extraction env (pilot off by default)"
```

---

## Task 9: End-to-end pilot smoke (manual)

Not a unit test — the integration proof. Run after all tasks.

- [ ] **Step 1: Start host services**

```bash
cd /Users/mccully/projects/joist-llm && ./scripts/local_extraction_services.sh
# confirm: curl -sf localhost:7200/health ; curl -sf localhost:7100/v1/models
```

- [ ] **Step 2: Bring up the suite with the pilot ON**

```bash
cd /Users/mccully/projects/mccully-construction-suite-test
BID_EXTRACTION_BACKEND=local OLMOCR_URL=http://host.docker.internal:7200 ./start.sh
```

- [ ] **Step 3: Upload a real Dickmann sub_bid via the UI**, confirm the review modal
  populates (vendor = the sub, amount matches), and check the logs show
  `model_used=local` (or `sonnet` on escalation). Pull the Mac off the network and confirm
  an upload still succeeds with `model_used=claude-fallback`.

- [ ] **Step 4: Document the result** in `docs/` (a short pilot-smoke note: which docs hit
  local vs sonnet vs fallback, observed latency, any issues).

---

## Self-Review (completed by plan author)

**Spec coverage:** LocalMLXClient drop-in (T3) · tier factory env-gated (T4) · backend-aware extract_from_text w/ local→sonnet(gate/amount)→claude-fallback + model_used (T5) · olmOCR sidecar (T1) + TextExtractor branch w/ tesseract fallback (T6) · filename hints (T7) · host services launcher (T2) · docker host reachability + env, pilot-off default (T8) · vendor rule baked into LocalMLXClient (T3) · no-think toggle (T3) · live-behind-review = unchanged review flow (T5/T7 leave the route's review/confirm intact) · e2e + fallback proof (T9). All spec sections map to a task.

**Placeholder scan:** none — every step has concrete code/commands. (Ops tasks T2/T8/T9 are inherently run-not-test; their verification commands are explicit.)

**Type consistency:** `get_extraction_client(tier)` (T4) used in T5; `LocalMLXClient.send_message(...)` signature (T3) matches `ClaudeClient` and the stub in T5; `extract_from_text(..., filename_amount, filename_vendor)` (T5) matches the route call (T7) and the test stubs; `_olmocr`/`_pdf_needs_ocr` (T6) match their tests; env var names (`BID_EXTRACTION_BACKEND`, `LOCAL_LLM_URL/MODEL/NO_THINK/TIMEOUT_S`, `OLMOCR_URL`) consistent across T3/T4/T6/T8.

**Risk note:** T5 rewrites a working function — its Step 4 runs the full existing `test_llm_extraction.py` to catch regressions, and the cloud path is preserved for `backend != local`.
