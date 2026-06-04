"""Local and cloud document parsers behind a unified Parser protocol, the
quota-metered parse cache (parse_documents / reparse_empty), empty-cache detection,
and char-window chunking (chunk_text).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping character windows. Deterministic, dep-free."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


_SCOPE_FOLDERS = {"contract_proposal", "bid_docs", "arch_admin"}
_DOC_SUFFIXES = {".pdf", ".docx"}


class Parser(Protocol):
    def to_markdown(self, path: Path) -> str: ...


class PypdfParser:
    """Local PDF text extraction (fallback / offline)."""

    def to_markdown(self, path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)


class DocxParser:
    """Local .docx text extraction."""

    def to_markdown(self, path: Path) -> str:
        import docx

        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs)


class LlamaParseParser:
    """LlamaParse v2 (cloud) -> markdown via the llama_cloud client. Uploads the doc to
    LlamaIndex's cloud and parses it with the given tier. tier="agentic" is OCR-capable,
    for the scanned / image-only docs pypdf could not read. Sends client documents to
    the cloud and spends LlamaParse credits.
    """

    def __init__(self, api_key: str | None = None, tier: str = "agentic", version: str = "latest"):
        from llama_cloud import LlamaCloud

        self._client = LlamaCloud(api_key=api_key)  # also reads LLAMA_CLOUD_API_KEY
        self._tier = tier
        self._version = version

    def to_markdown(self, path: Path) -> str:
        uploaded = self._client.files.create(file=str(path), purpose="parse")
        result = self._client.parsing.parse(
            file_id=uploaded.id,
            tier=self._tier,
            version=self._version,
            expand=["markdown"],
        )
        # result.markdown is a Markdown object whose .pages is a list of per-page
        # results; successful pages carry .markdown text, failed pages carry .error
        # and no .markdown. Join only the successful pages — a fully-failed doc yields
        # "" and is counted still_empty by reparse_empty rather than crashing.
        return _join_markdown_pages(result.markdown)


def _join_markdown_pages(markdown) -> str:
    """Join the successful pages of a LlamaParse v2 Markdown result. Failed pages
    (success=False, no .markdown) contribute nothing — a fully-failed doc yields ""."""
    return "\n\n".join(page.markdown for page in markdown.pages if page.success)


def _in_scope(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    return bool(_SCOPE_FOLDERS & parts) and path.suffix.lower() in _DOC_SUFFIXES


def _cache_path(root: Path, cache: Path, path: Path) -> Path:
    """Cache target mirroring the doc's full relative path with `.md` appended.

    Keeping the folder AND original suffix (not a flat `<project>/<stem>.md`) prevents
    collisions where two in-scope docs share a stem — e.g. `spec.pdf` in both bid_docs
    and arch_admin, or `spec.pdf` + `spec.docx` in one folder — which would otherwise
    silently drop the second doc and mis-count the page budget.
    """
    rel = path.relative_to(root)
    return cache / rel.parent / (rel.name + ".md")


def _page_count(path: Path) -> int:
    """Best-effort page count for quota budgeting (1 for non-pdf / unreadable)."""
    if path.suffix.lower() != ".pdf":
        return 1
    try:
        from pypdf import PdfReader

        return max(1, len(PdfReader(str(path)).pages))
    except Exception:
        return 1


def estimate_pages(root: Path, cache: Path) -> int:
    """Total pages of in-scope, not-yet-cached docs — run before spending quota."""
    total = 0
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        if _cache_path(root, cache, path).exists():
            continue
        total += _page_count(path)
    return total


def find_empty_cached(root: Path, cache: Path, min_bytes: int = 50) -> list[Path]:
    """In-scope source docs whose cache markdown is missing or smaller than min_bytes
    (pypdf extracted ~nothing — image-only/scanned). These are the OCR candidates.
    """
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        cp = _cache_path(root, cache, path)
        if not cp.exists() or cp.stat().st_size < min_bytes:
            out.append(path)
    return out


def reparse_empty(
    root: Path,
    cache: Path,
    parser: Parser,
    min_bytes: int = 50,
    max_docs: int | None = None,
    max_pages: int | None = None,
) -> dict:
    """Re-parse ONLY the empty/missing cache entries (via an OCR-capable parser),
    overwriting them in place. Non-empty cache is never touched. A doc that still
    yields < min_bytes after re-parse is counted as still_empty, not silently dropped.

    max_docs caps the number of parse attempts (each attempt uploads + spends quota),
    so it bounds spend even when docs come back still_empty or failed.
    """
    attempted = reparsed = still_empty = failed = pages_used = 0
    for path in find_empty_cached(root, cache, min_bytes):
        if max_docs is not None and attempted >= max_docs:
            break
        pages = _page_count(path)
        if max_pages is not None and pages_used + pages > max_pages:
            break
        attempted += 1
        try:
            markdown = parser.to_markdown(path)
        except Exception:
            failed += 1
            continue
        cp = _cache_path(root, cache, path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(markdown, encoding="utf-8")
        pages_used += pages
        if len(markdown.strip()) < min_bytes:
            still_empty += 1
        else:
            reparsed += 1
    return {
        "reparsed": reparsed,
        "still_empty": still_empty,
        "failed": failed,
        "pages_used": pages_used,
    }


def parse_documents(
    root: Path,
    cache: Path,
    parser: Parser,
    fallback: Parser | None = None,
    max_docs: int | None = None,
    max_pages: int | None = None,
) -> dict:
    """Parse in-scope docs to cached markdown. Idempotent (skips cached). Honors a
    per-run doc and/or page budget. Falls back to `fallback` when `parser` raises.
    """
    parsed = skipped_cached = failed = pages_used = fallback_used = 0
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        cache_path = _cache_path(root, cache, path)
        if cache_path.exists():
            skipped_cached += 1
            continue
        if max_docs is not None and parsed >= max_docs:
            break
        pages = _page_count(path)
        if max_pages is not None and pages_used + pages > max_pages:
            break
        used_fallback = False
        try:
            markdown = parser.to_markdown(path)
        except Exception:
            if fallback is None:
                failed += 1
                continue
            try:
                markdown = fallback.to_markdown(path)
                used_fallback = True
            except Exception:
                failed += 1
                continue
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(markdown, encoding="utf-8")
        parsed += 1
        pages_used += pages
        if used_fallback:
            fallback_used += 1
    return {
        "parsed": parsed,
        "skipped_cached": skipped_cached,
        "failed": failed,
        "pages_used": pages_used,
        "fallback_used": fallback_used,
    }
