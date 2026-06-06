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
        model,
        pdf_path,
        load_prompt("ocr_extract"),
        dpi=200,
        max_side=2048,
        max_pages=max_pages,
        timeout_s=300,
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
