# Vision Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the benchmark runner to evaluate local vision models against real construction blueprint images, with performance metrics and quality scoring.

**Architecture:** Add vision benchmark functions to the existing `run_benchmarks.py`. PDF pages are converted to PNG via `pdf2image`/poppler, base64-encoded, and sent to Ollama's OpenAI-compatible API as multimodal messages. A YAML manifest defines the curated test set with expected answers for automated rubric scoring.

**Tech Stack:** pdf2image (poppler), pyyaml, openai client (existing), Ollama vision models (llava:13b, qwen2.5vl:7b, gemma3:12b, gemma3:4b)

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `pyproject.toml` | Modify | Add benchmark optional deps (pdf2image, pyyaml) |
| `benchmarks/run_benchmarks.py` | Modify | Add vision benchmark functions, CLI flags, scoring |
| `benchmarks/images/manifest.yaml` | Create | Image metadata + rubric expectations |
| `benchmarks/prompts/vision_describe.txt` | Create | Describe prompt template |
| `benchmarks/prompts/vision_extract_floor.txt` | Create | Floor plan extraction prompt |
| `benchmarks/prompts/vision_extract_detail.txt` | Create | Detail extraction prompt |
| `benchmarks/prompts/vision_qa.txt` | Create | Q&A prompt template (question placeholder) |
| `benchmarks/prompts/vision_schedule.txt` | Create | Schedule extraction prompt |
| `tests/test_vision_benchmark.py` | Create | Tests for vision benchmark helpers |

---

### Task 1: Add benchmark dependencies to pyproject.toml

**Files:**
- Modify: `pyproject.toml:16-21`

- [ ] **Step 1: Add benchmark optional dependency group**

Add a `benchmark` group alongside the existing `dev` group in `pyproject.toml`:

```toml
[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.25.0",
    "ruff>=0.12.0",
]
benchmark = [
    "pdf2image>=1.17.0",
    "pyyaml>=6.0",
]
```

- [ ] **Step 2: Install the new dependencies**

Run:
```bash
pip install -e ".[benchmark]"
```

Expected: Installs pdf2image and pyyaml without errors.

- [ ] **Step 3: Install poppler system dependency**

Run:
```bash
brew install poppler
```

Expected: Installs poppler (provides `pdftoppm` binary). Verify:
```bash
which pdftoppm
```
Should print a path like `/opt/homebrew/bin/pdftoppm`.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml
git commit -m "Add benchmark optional dependencies (pdf2image, pyyaml)"
```

---

### Task 2: Create vision prompt templates

**Files:**
- Create: `benchmarks/prompts/vision_describe.txt`
- Create: `benchmarks/prompts/vision_extract_floor.txt`
- Create: `benchmarks/prompts/vision_extract_detail.txt`
- Create: `benchmarks/prompts/vision_qa.txt`
- Create: `benchmarks/prompts/vision_schedule.txt`

- [ ] **Step 1: Create describe prompt**

Write `benchmarks/prompts/vision_describe.txt`:

```text
Describe this construction drawing. Identify the drawing type (floor plan, elevation, section, detail, schedule, title sheet), list the major elements visible, and note any text labels or dimensions you can read. Be specific about what you observe.
```

- [ ] **Step 2: Create floor plan extraction prompt**

Write `benchmarks/prompts/vision_extract_floor.txt`:

```text
Extract all room names, room numbers, and dimensions visible in this floor plan. Return ONLY valid JSON in this format:
{"rooms": [{"name": "", "number": "", "dimensions": ""}], "total_rooms": 0}
```

- [ ] **Step 3: Create detail extraction prompt**

Write `benchmarks/prompts/vision_extract_detail.txt`:

```text
Extract all material callouts and specifications visible in this construction detail. Return ONLY valid JSON in this format:
{"materials": [{"name": "", "specification": "", "location": ""}], "detail_title": ""}
```

- [ ] **Step 4: Create Q&A prompt template**

Write `benchmarks/prompts/vision_qa.txt`:

```text
Look at this construction drawing and answer the following question. Be specific and cite any dimensions, labels, or notes you can read from the drawing.

Question: {question}
```

- [ ] **Step 5: Create schedule extraction prompt**

Write `benchmarks/prompts/vision_schedule.txt`:

```text
Extract the complete schedule/table data from this construction drawing. Return ONLY valid JSON in this format:
{"schedule_type": "", "entries": [{"mark": "", "description": "", "size": "", "notes": ""}]}
```

- [ ] **Step 6: Commit**

```bash
git add benchmarks/prompts/vision_*.txt
git commit -m "Add vision prompt templates for describe, extract, Q&A, and schedule tasks"
```

---

### Task 3: Create image manifest schema and stub

**Files:**
- Create: `benchmarks/images/manifest.yaml`

- [ ] **Step 1: Create the images directory**

```bash
mkdir -p benchmarks/images
```

- [ ] **Step 2: Create manifest.yaml with placeholder structure**

Write `benchmarks/images/manifest.yaml`:

```yaml
# Vision benchmark image manifest.
# Each entry defines a curated test image, its source, and scoring criteria.
# Expected values (rooms, counts, answers) must be filled in after
# reviewing the actual blueprint pages.

images:
  - file: floor_plan_level1.png
    source: "11.10.25_Drawing Set_Nackard.pdf"
    page: 0  # UPDATE after reviewing PDF pages
    sheet_type: floor_plan
    prompt_types: [describe, extract, qa]
    extract_prompt_file: vision_extract_floor.txt
    extract_expected:
      min_count: 3
      expected_names: []  # UPDATE: e.g. ["Lobby", "Office", "Restroom"]
    qa_questions:
      - question: "What is the overall building width shown on this plan?"
        expected_contains: []  # UPDATE: e.g. ["feet", "ft"]

  - file: elevation_east.png
    source: "11.10.25_Drawing Set_Nackard.pdf"
    page: 0  # UPDATE after reviewing PDF pages
    sheet_type: elevation
    prompt_types: [describe, qa]
    qa_questions:
      - question: "What materials are visible on the exterior facade?"
        expected_contains: []  # UPDATE after reviewing

  - file: building_section.png
    source: "Nackard_CD_RPBI.pdf"
    page: 0  # UPDATE after reviewing PDF pages
    sheet_type: section
    prompt_types: [describe, qa]
    qa_questions:
      - question: "What is the floor-to-floor height shown in this section?"
        expected_contains: []  # UPDATE after reviewing

  - file: wall_detail.png
    source: "Nackard_CD_RPBI.pdf"
    page: 0  # UPDATE after reviewing PDF pages
    sheet_type: detail
    prompt_types: [describe, extract, qa]
    extract_prompt_file: vision_extract_detail.txt
    extract_expected:
      min_count: 2
      expected_names: []  # UPDATE: e.g. ["gypsum board", "insulation"]
    qa_questions:
      - question: "What material is specified for the exterior wall assembly?"
        expected_contains: []  # UPDATE after reviewing

  - file: door_schedule.png
    source: "11.10.25_Drawing Set_Nackard.pdf"
    page: 0  # UPDATE after reviewing PDF pages
    sheet_type: schedule
    prompt_types: [describe, schedule]
    schedule_expected:
      min_entries: 3
      expected_marks: []  # UPDATE: e.g. ["1", "2", "3"]

  - file: title_sheet.png
    source: "11.10.25_Drawing Set_Nackard.pdf"
    page: 0  # UPDATE - typically page 1
    sheet_type: title_sheet
    prompt_types: [describe]
```

- [ ] **Step 3: Commit**

```bash
git add benchmarks/images/manifest.yaml
git commit -m "Add vision benchmark image manifest with curated test set structure"
```

---

### Task 4: Add image loading and base64 encoding helpers with tests

**Files:**
- Modify: `benchmarks/run_benchmarks.py:1-18` (imports)
- Modify: `benchmarks/run_benchmarks.py:74-82` (after load_prompt)
- Create: `tests/test_vision_benchmark.py`

- [ ] **Step 1: Write tests for image helpers**

Write `tests/test_vision_benchmark.py`:

```python
from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


# We'll import from run_benchmarks after implementation
# For now, define the test expectations


@pytest.fixture
def tiny_png(tmp_path: Path) -> Path:
    """Create a minimal valid 1x1 white PNG for testing."""
    import struct
    import zlib

    def make_png() -> bytes:
        signature = b"\x89PNG\r\n\x1a\n"

        def chunk(chunk_type: bytes, data: bytes) -> bytes:
            c = chunk_type + data
            crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            return struct.pack(">I", len(data)) + c + crc

        ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        raw_row = b"\x00\xff\xff\xff"
        idat_data = zlib.compress(raw_row)
        return signature + chunk(b"IHDR", ihdr_data) + chunk(b"IDAT", idat_data) + chunk(b"IEND", b"")

    png_path = tmp_path / "test.png"
    png_path.write_bytes(make_png())
    return png_path


@pytest.fixture
def sample_manifest(tmp_path: Path, tiny_png: Path) -> Path:
    """Create a minimal manifest for testing."""
    import shutil

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    shutil.copy(tiny_png, images_dir / "test_floor_plan.png")

    manifest = {
        "images": [
            {
                "file": "test_floor_plan.png",
                "source": "test.pdf",
                "page": 1,
                "sheet_type": "floor_plan",
                "prompt_types": ["describe", "extract"],
                "extract_prompt_file": "vision_extract_floor.txt",
                "extract_expected": {
                    "min_count": 2,
                    "expected_names": ["Lobby", "Office"],
                },
                "qa_questions": [
                    {
                        "question": "How wide is the building?",
                        "expected_contains": ["feet"],
                    }
                ],
            }
        ]
    }
    manifest_path = images_dir / "manifest.yaml"
    manifest_path.write_text(yaml.dump(manifest))
    return manifest_path


def test_encode_image_base64(tiny_png: Path) -> None:
    from benchmarks.run_benchmarks import encode_image_base64

    result = encode_image_base64(tiny_png)
    assert isinstance(result, str)
    # Should be valid base64
    decoded = base64.b64decode(result)
    # Should start with PNG signature
    assert decoded[:4] == b"\x89PNG"


def test_encode_image_base64_missing_file() -> None:
    from benchmarks.run_benchmarks import encode_image_base64

    with pytest.raises(FileNotFoundError):
        encode_image_base64(Path("/nonexistent/image.png"))


def test_load_manifest(sample_manifest: Path) -> None:
    from benchmarks.run_benchmarks import load_manifest

    images = load_manifest(sample_manifest)
    assert len(images) == 1
    assert images[0]["file"] == "test_floor_plan.png"
    assert images[0]["sheet_type"] == "floor_plan"
    assert "describe" in images[0]["prompt_types"]


def test_build_vision_message(tiny_png: Path) -> None:
    from benchmarks.run_benchmarks import build_vision_message

    messages = build_vision_message(tiny_png, "Describe this image.")
    assert len(messages) == 1
    msg = messages[0]
    assert msg["role"] == "user"
    assert isinstance(msg["content"], list)
    assert len(msg["content"]) == 2
    # First content block is the image
    assert msg["content"][0]["type"] == "image_url"
    assert msg["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    # Second content block is the text
    assert msg["content"][1]["type"] == "text"
    assert msg["content"][1]["text"] == "Describe this image."


def test_score_extraction_valid_json() -> None:
    from benchmarks.run_benchmarks import score_extraction

    response = '{"rooms": [{"name": "Lobby"}, {"name": "Office"}, {"name": "Closet"}]}'
    expected = {"min_count": 2, "expected_names": ["Lobby", "Office"]}
    score = score_extraction(response, expected)

    assert score["valid_json"] is True
    assert score["items_found"] >= 2
    assert score["expected_names_matched"] == 2
    assert score["expected_names_total"] == 2
    assert 0.0 <= score["score"] <= 1.0


def test_score_extraction_invalid_json() -> None:
    from benchmarks.run_benchmarks import score_extraction

    response = "This is not JSON at all"
    expected = {"min_count": 2, "expected_names": ["Lobby"]}
    score = score_extraction(response, expected)

    assert score["valid_json"] is False
    assert score["score"] == 0.0


def test_score_extraction_partial_match() -> None:
    from benchmarks.run_benchmarks import score_extraction

    response = '{"rooms": [{"name": "Lobby"}]}'
    expected = {"min_count": 3, "expected_names": ["Lobby", "Office", "Restroom"]}
    score = score_extraction(response, expected)

    assert score["valid_json"] is True
    assert score["expected_names_matched"] == 1
    assert score["expected_names_total"] == 3
    assert 0.0 < score["score"] < 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
pytest tests/test_vision_benchmark.py -v
```

Expected: All tests FAIL with `ImportError` or `ModuleNotFoundError` since the functions don't exist yet.

- [ ] **Step 3: Add imports to run_benchmarks.py**

Add at the top of `benchmarks/run_benchmarks.py`, after the existing imports:

```python
import base64

import yaml
```

- [ ] **Step 4: Add IMAGES_DIR constant**

Add after the existing `RESULTS_DIR` constant on line 22:

```python
IMAGES_DIR = Path(__file__).parent / "images"
```

- [ ] **Step 5: Implement encode_image_base64**

Add after the `load_prompt` function (after line 82):

```python
def encode_image_base64(image_path: Path) -> str:
    """Encode an image file to base64 string."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")
```

- [ ] **Step 6: Implement load_manifest**

Add after `encode_image_base64`:

```python
def load_manifest(manifest_path: Path | None = None) -> list[dict]:
    """Load the vision benchmark image manifest."""
    path = manifest_path or (IMAGES_DIR / "manifest.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    data = yaml.safe_load(path.read_text())
    return data.get("images", [])
```

- [ ] **Step 7: Implement build_vision_message**

Add after `load_manifest`:

```python
def build_vision_message(image_path: Path, prompt_text: str) -> list[dict]:
    """Build a multimodal message with an image and text prompt."""
    b64 = encode_image_base64(image_path)
    suffix = image_path.suffix.lstrip(".").lower()
    mime = f"image/{suffix}" if suffix != "jpg" else "image/jpeg"
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                },
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
```

- [ ] **Step 8: Implement score_extraction**

Add after `build_vision_message`:

```python
def score_extraction(response: str, expected: dict) -> dict:
    """Score a structured extraction response against expected values.

    Returns a dict with valid_json, items_found, expected_names_matched,
    expected_names_total, and a composite score (0.0 - 1.0).
    """
    result = {
        "valid_json": False,
        "items_found": 0,
        "expected_names_matched": 0,
        "expected_names_total": len(expected.get("expected_names", [])),
        "score": 0.0,
    }

    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return result

    result["valid_json"] = True

    # Find the first list value in the parsed JSON (rooms, materials, entries, etc.)
    items = []
    for v in parsed.values():
        if isinstance(v, list):
            items = v
            break
    result["items_found"] = len(items)

    # Check expected names against all string values in items
    expected_names = expected.get("expected_names", [])
    all_values = " ".join(
        str(v).lower() for item in items if isinstance(item, dict) for v in item.values()
    )
    matched = sum(1 for name in expected_names if name.lower() in all_values)
    result["expected_names_matched"] = matched

    # Composite score
    min_count = expected.get("min_count", 0)
    count_score = min(len(items) / max(min_count, 1), 1.0)
    names_score = matched / max(len(expected_names), 1)
    result["score"] = round(0.3 + (0.35 * count_score) + (0.35 * names_score), 3)

    return result
```

- [ ] **Step 9: Run tests to verify they pass**

Run:
```bash
pytest tests/test_vision_benchmark.py -v
```

Expected: All 7 tests PASS.

- [ ] **Step 10: Commit**

```bash
git add benchmarks/run_benchmarks.py tests/test_vision_benchmark.py
git commit -m "Add vision benchmark helpers: image encoding, manifest loading, scoring"
```

---

### Task 5: Add PDF-to-image conversion utility

**Files:**
- Modify: `benchmarks/run_benchmarks.py` (add convert function)
- Modify: `tests/test_vision_benchmark.py` (add convert test)

- [ ] **Step 1: Write test for convert_pdf_page**

Add to `tests/test_vision_benchmark.py`:

```python
def test_convert_pdf_page_missing_file() -> None:
    from benchmarks.run_benchmarks import convert_pdf_page

    with pytest.raises(FileNotFoundError):
        convert_pdf_page(Path("/nonexistent.pdf"), page=1, output=Path("/tmp/out.png"))
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_vision_benchmark.py::test_convert_pdf_page_missing_file -v
```

Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement convert_pdf_page**

Add to `benchmarks/run_benchmarks.py` after the `score_extraction` function:

```python
def convert_pdf_page(pdf_path: Path, page: int, output: Path, dpi: int = 200) -> Path:
    """Convert a single PDF page to a PNG image.

    Args:
        pdf_path: Path to the PDF file.
        page: 1-based page number to convert.
        output: Path for the output PNG file.
        dpi: Resolution for conversion (default 200 — good balance for blueprints).
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    from pdf2image import convert_from_path

    images = convert_from_path(
        pdf_path,
        first_page=page,
        last_page=page,
        dpi=dpi,
        fmt="png",
    )
    if not images:
        raise ValueError(f"No image produced for page {page} of {pdf_path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(output, "PNG")
    return output
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_vision_benchmark.py::test_convert_pdf_page_missing_file -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/run_benchmarks.py tests/test_vision_benchmark.py
git commit -m "Add PDF-to-image conversion utility for blueprint page extraction"
```

---

### Task 6: Add vision benchmark runner function

**Files:**
- Modify: `benchmarks/run_benchmarks.py` (add `run_vision_benchmark` and `run_vision_benchmarks`)

- [ ] **Step 1: Write test for run_vision_benchmark**

Add to `tests/test_vision_benchmark.py`:

```python
def test_run_vision_benchmark_builds_correct_messages(tiny_png: Path) -> None:
    """Verify the vision benchmark builds multimodal messages correctly."""
    from benchmarks.run_benchmarks import build_vision_message

    prompt = "Describe this construction drawing."
    messages = build_vision_message(tiny_png, prompt)

    # Should produce a single user message with image + text content
    assert len(messages) == 1
    content = messages[0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[1]["type"] == "text"
    assert content[1]["text"] == prompt
```

- [ ] **Step 2: Run test to verify it passes**

This test uses `build_vision_message` which already exists. Run:
```bash
pytest tests/test_vision_benchmark.py::test_run_vision_benchmark_builds_correct_messages -v
```

Expected: PASS (this validates the message structure the runner will use).

- [ ] **Step 3: Implement run_vision_benchmark**

Add to `benchmarks/run_benchmarks.py` after `convert_pdf_page`:

```python
def run_vision_benchmark(
    client: OpenAI,
    model: str,
    image_path: Path,
    prompt_name: str,
    prompt_text: str,
) -> BenchmarkResult:
    """Run a single vision model benchmark with streaming to measure TTFT."""
    first_token_time = None
    tokens = []
    messages = build_vision_message(image_path, prompt_text)
    start = time.perf_counter()

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.1,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                tokens.append(chunk.choices[0].delta.content)

        end = time.perf_counter()
        total_time_ms = (end - start) * 1000
        ttft_ms = (first_token_time - start) * 1000 if first_token_time else total_time_ms
        response_text = "".join(tokens)
        total_tokens = len(tokens)
        tps = total_tokens / (end - (first_token_time or start)) if first_token_time else 0

        return BenchmarkResult(
            model=model,
            prompt_name=f"vision_{prompt_name}",
            time_to_first_token_ms=round(ttft_ms, 1),
            total_time_ms=round(total_time_ms, 1),
            total_tokens=total_tokens,
            tokens_per_sec=round(tps, 1),
            response=response_text,
        )

    except Exception as e:
        end = time.perf_counter()
        return BenchmarkResult(
            model=model,
            prompt_name=f"vision_{prompt_name}",
            time_to_first_token_ms=0,
            total_time_ms=round((end - start) * 1000, 1),
            total_tokens=0,
            tokens_per_sec=0,
            response="",
            error=str(e),
        )
```

- [ ] **Step 4: Implement run_vision_benchmarks**

Add after `run_vision_benchmark`:

```python
VISION_PROMPT_TYPES = ["describe", "extract", "qa", "schedule"]


def run_vision_benchmarks(
    models: list[str] | None = None,
    prompt_filter: str | None = None,
) -> BenchmarkRun:
    """Run vision benchmarks across models and curated images."""
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    available = get_available_models(client)

    target_models = models or VISION_MODELS
    target_models = [m for m in target_models if m in available]

    if not target_models:
        print(f"No vision models available. Available: {available}")
        return BenchmarkRun()

    manifest = load_manifest()
    if not manifest:
        print("No images in manifest. Run --convert to create test images first.")
        return BenchmarkRun()

    print(f"Vision models to benchmark: {target_models}")
    print(f"Images in manifest: {len(manifest)}")

    run = BenchmarkRun()

    for model in target_models:
        print(f"\n{'=' * 60}")
        print(f"Vision Model: {model}")
        print(f"{'=' * 60}")

        for entry in manifest:
            image_path = IMAGES_DIR / entry["file"]
            if not image_path.exists():
                print(f"  SKIP {entry['file']} (not found)")
                continue

            prompt_types = entry.get("prompt_types", ["describe"])
            if prompt_filter:
                prompt_types = [p for p in prompt_types if prompt_filter in p]

            for ptype in prompt_types:
                label = f"{entry['file']}:{ptype}"
                print(f"  {label}...", end=" ", flush=True)

                if ptype == "describe":
                    prompt_text = load_prompt("vision_describe")
                elif ptype == "extract":
                    prompt_file = entry.get("extract_prompt_file", "vision_extract_floor.txt")
                    prompt_text = load_prompt(prompt_file.replace(".txt", ""))
                elif ptype == "qa":
                    questions = entry.get("qa_questions", [])
                    if not questions:
                        print("SKIP (no questions)")
                        continue
                    qa_template = load_prompt("vision_qa")
                    for q in questions:
                        q_label = f"{label}:{q['question'][:30]}"
                        print(f"\n    Q: {q['question'][:60]}...", end=" ", flush=True)
                        prompt_text = qa_template.replace("{question}", q["question"])
                        result = run_vision_benchmark(
                            client, model, image_path, f"qa_{entry['file']}", prompt_text,
                        )
                        run.results.append(asdict(result))
                        if result.error:
                            print(f"ERROR: {result.error}")
                        else:
                            print(f"TTFT: {result.time_to_first_token_ms}ms")
                    continue
                elif ptype == "schedule":
                    prompt_text = load_prompt("vision_schedule")
                else:
                    print(f"SKIP (unknown type: {ptype})")
                    continue

                result = run_vision_benchmark(
                    client, model, image_path, f"{ptype}_{entry['file']}", prompt_text,
                )
                run.results.append(asdict(result))

                if result.error:
                    print(f"ERROR: {result.error}")
                else:
                    print(f"TTFT: {result.time_to_first_token_ms}ms, Tok/s: {result.tokens_per_sec}")

                    # Auto-score extraction and schedule prompts
                    if ptype == "extract" and "extract_expected" in entry:
                        score = score_extraction(result.response, entry["extract_expected"])
                        print(f"    Score: {score['score']} (JSON: {score['valid_json']}, "
                              f"names: {score['expected_names_matched']}/{score['expected_names_total']})")
                    elif ptype == "schedule" and "schedule_expected" in entry:
                        score = score_extraction(result.response, entry["schedule_expected"])
                        print(f"    Score: {score['score']} (JSON: {score['valid_json']})")

    return run
```

- [ ] **Step 5: Run all tests to verify nothing is broken**

Run:
```bash
pytest tests/test_vision_benchmark.py -v
```

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add benchmarks/run_benchmarks.py tests/test_vision_benchmark.py
git commit -m "Add vision benchmark runner with per-image prompt type routing and scoring"
```

---

### Task 7: Add CLI flags and update main()

**Files:**
- Modify: `benchmarks/run_benchmarks.py:1-7` (docstring)
- Modify: `benchmarks/run_benchmarks.py:271-289` (main function)

- [ ] **Step 1: Update module docstring**

Replace the docstring at the top of `benchmarks/run_benchmarks.py`:

```python
"""Benchmark runner for local LLM model evaluation.

Usage:
    python benchmarks/run_benchmarks.py                    # Run all text models, all prompts
    python benchmarks/run_benchmarks.py --model qwen2.5:7b # Single model
    python benchmarks/run_benchmarks.py --prompt cost_estimate  # Single prompt
    python benchmarks/run_benchmarks.py --vision               # Run vision benchmarks
    python benchmarks/run_benchmarks.py --vision --model qwen2.5vl:7b  # Single vision model
    python benchmarks/run_benchmarks.py --vision --prompt describe     # Single vision prompt type
    python benchmarks/run_benchmarks.py --all                  # Run text + vision benchmarks
    python benchmarks/run_benchmarks.py --convert --pdf FILE --page N --output FILE  # Convert PDF page
"""
```

- [ ] **Step 2: Update save_results to support vision prefix**

Replace the `save_results` function:

```python
def save_results(run: BenchmarkRun, prefix: str = "benchmark") -> Path:
    """Save benchmark results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{prefix}-{ts}.json"
    path.write_text(json.dumps(asdict(run), indent=2))
    return path
```

- [ ] **Step 3: Update print_summary to show quality scores**

Replace the `print_summary` function:

```python
def print_summary(run: BenchmarkRun, title: str = "SUMMARY") -> None:
    """Print a summary comparison table."""
    print(f"\n{'=' * 80}")
    print(title)
    print(f"{'=' * 80}")
    print(f"{'Model':<25} {'Prompt':<30} {'TTFT(ms)':>10} {'Total(ms)':>10} {'Tok/s':>8}")
    print("-" * 90)
    for r in run.results:
        if not r["error"]:
            print(
                f"{r['model']:<25} {r['prompt_name']:<30} "
                f"{r['time_to_first_token_ms']:>10.1f} "
                f"{r['total_time_ms']:>10.1f} "
                f"{r['tokens_per_sec']:>8.1f}"
            )
```

- [ ] **Step 4: Replace main() with updated CLI**

Replace the entire `main` function:

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local LLMs for Joist")
    parser.add_argument("--model", help="Benchmark a single model")
    parser.add_argument("--prompt", help="Filter to prompts containing this string")
    parser.add_argument("--vision", action="store_true", help="Run vision benchmarks")
    parser.add_argument("--all", action="store_true", help="Run text + vision benchmarks")
    parser.add_argument("--convert", action="store_true", help="Convert a PDF page to PNG")
    parser.add_argument("--pdf", help="PDF file path (for --convert)")
    parser.add_argument("--page", type=int, help="Page number, 1-based (for --convert)")
    parser.add_argument("--output", help="Output PNG path (for --convert)")
    parser.add_argument("--dpi", type=int, default=200, help="DPI for PDF conversion (default 200)")
    args = parser.parse_args()

    if args.convert:
        if not all([args.pdf, args.page, args.output]):
            parser.error("--convert requires --pdf, --page, and --output")
        out = convert_pdf_page(Path(args.pdf), args.page, Path(args.output), dpi=args.dpi)
        print(f"Saved: {out}")
        return

    models = [args.model] if args.model else None
    run_text = args.all or not args.vision
    run_vis = args.all or args.vision

    if run_vis:
        vis_run = run_vision_benchmarks(models=models, prompt_filter=args.prompt)
        if vis_run.results:
            path = save_results(vis_run, prefix="vision-benchmark")
            print_summary(vis_run, title="VISION SUMMARY")
            print(f"\nVision results saved to: {path}")
        else:
            print("No vision results generated.")

    if run_text:
        text_run = run_benchmarks(models=models, prompt_filter=args.prompt)
        if text_run.results:
            path = save_results(text_run)
            print_summary(text_run)
            print(f"\nText results saved to: {path}")
        else:
            print("No text results generated.")
```

- [ ] **Step 6: Run all tests**

Run:
```bash
pytest tests/test_vision_benchmark.py -v
```

Expected: All tests PASS.

- [ ] **Step 7: Verify CLI help output**

Run:
```bash
python benchmarks/run_benchmarks.py --help
```

Expected: Shows all new flags (--vision, --all, --convert, --pdf, --page, --output, --dpi).

- [ ] **Step 8: Commit**

```bash
git add benchmarks/run_benchmarks.py
git commit -m "Add --vision, --all, --convert CLI flags to benchmark runner"
```

---

### Task 8: Curate test images from blueprint PDFs

This is a manual/interactive task. The engineer must view PDF pages and select representative sheets.

**Files:**
- Modify: `benchmarks/images/manifest.yaml` (update page numbers and expected values)
- Create: 4-6 PNG files in `benchmarks/images/`

- [ ] **Step 1: Start ollama**

```bash
ollama serve &
```

Wait a few seconds, then verify:
```bash
ollama list
```

Expected: Shows available models.

- [ ] **Step 2: Pull vision models**

```bash
ollama pull llava:13b
ollama pull qwen2.5vl:7b
```

Expected: Downloads complete. `gemma3:12b` and `gemma3:4b` should already be available.

- [ ] **Step 3: Convert all pages of both PDFs for review**

```bash
mkdir -p /tmp/blueprint-review

python -c "
from pdf2image import convert_from_path
from pathlib import Path

for pdf in Path('blueprints').glob('*.pdf'):
    print(f'Converting {pdf.name}...')
    images = convert_from_path(pdf, dpi=150)
    for i, img in enumerate(images, 1):
        out = Path(f'/tmp/blueprint-review/{pdf.stem}_page{i:02d}.png')
        img.save(out, 'PNG')
        print(f'  Page {i}: {out}')
"
```

Expected: Creates numbered PNGs in `/tmp/blueprint-review/` for both PDFs.

- [ ] **Step 4: Review pages and select the curated set**

Open `/tmp/blueprint-review/` in Finder and identify:
- A floor plan page
- An elevation page
- A building section page
- A wall detail page
- A door/window schedule page (if present)
- The title sheet (usually page 1)

- [ ] **Step 5: Convert selected pages at benchmark DPI**

For each selected page, run the conversion:

```bash
python benchmarks/run_benchmarks.py --convert \
  --pdf "blueprints/11.10.25_Drawing Set_Nackard.pdf" \
  --page <PAGE_NUMBER> \
  --output benchmarks/images/<filename>.png
```

Repeat for each image in the curated set (floor_plan_level1.png, elevation_east.png, building_section.png, wall_detail.png, door_schedule.png, title_sheet.png).

- [ ] **Step 6: Update manifest.yaml with correct page numbers and expected values**

Open each curated PNG, note:
- Room names/numbers (for floor plan)
- Material callouts (for detail)
- Schedule entries (for schedule)
- Answers to Q&A questions

Update `benchmarks/images/manifest.yaml` with the actual values.

- [ ] **Step 7: Commit curated images and updated manifest**

```bash
git add benchmarks/images/
git commit -m "Add curated blueprint test images and populate manifest expected values"
```

---

### Task 9: Run vision benchmarks and verify end-to-end

**Files:**
- No new files — this validates the full pipeline

- [ ] **Step 1: Verify ollama is running with vision models**

```bash
ollama ps
```

Expected: Shows at least one loaded model. If empty, run `ollama run llava:13b ""` to warm it up.

- [ ] **Step 2: Run vision benchmarks for a single model first**

```bash
python benchmarks/run_benchmarks.py --vision --model llava:13b
```

Expected: Runs through all curated images with all applicable prompt types. Prints TTFT, throughput, and quality scores for extraction tasks. Saves results to `benchmarks/results/vision-benchmark-*.json`.

- [ ] **Step 3: Review the output**

Check:
- Did all images get processed?
- Are TTFT and throughput numbers reasonable?
- Did extraction scoring produce non-zero scores?
- Were Q&A responses coherent when you read them in the JSON?

- [ ] **Step 4: Run full vision benchmarks**

```bash
python benchmarks/run_benchmarks.py --vision
```

Expected: Benchmarks all four vision models. Takes a while — each model processes all images with all prompt types.

- [ ] **Step 5: Run combined text + vision benchmarks**

```bash
python benchmarks/run_benchmarks.py --all
```

Expected: Produces both `vision-benchmark-*.json` and `benchmark-*.json` results files.

- [ ] **Step 6: Commit any fixes discovered during end-to-end testing**

```bash
git add -A
git commit -m "Fix issues discovered during end-to-end vision benchmark run"
```

Only create this commit if there were fixes needed. Skip if everything worked.

---

### Task 10: Update findings document with vision results

**Files:**
- Modify: `docs/findings.md:29-30` (replace "Vision: Not benchmarked" section)

- [ ] **Step 1: Analyze vision benchmark results**

Review the JSON results files and identify:
- Best vision model by TTFT
- Best vision model by throughput
- Best vision model by extraction quality score
- Any models that failed or produced unusable output

- [ ] **Step 2: Update the Vision section in findings.md**

Replace the current placeholder:

```markdown
### Vision: Not benchmarked

Needs actual blueprint images. Deferred.
```

With actual results. Format should match the existing sections — a recommendation with rationale, a runner-up, and a results table. Example structure:

```markdown
### Best Vision Model: [model name]

Use for blueprint image analysis. [TTFT]ms TTFT, [throughput] tok/s. [Quality notes].

### Vision Runner-up: [model name]

[Comparison notes].

### Vision Results

| Model | Avg TTFT (ms) | Avg Tok/s | Describe Quality | Extract Score | Notes |
|---|---|---|---|---|---|
| ... | ... | ... | ... | ... | ... |
```

Fill in with actual numbers from the benchmark run.

- [ ] **Step 3: Remove "Vision models not benchmarked" from Known Limitations**

In the Known Limitations section, remove or update the bullet:
```
- Vision models not benchmarked. Blueprint image parsing is a key Joist use case; this needs a dedicated pass with actual images.
```

- [ ] **Step 4: Update Next Steps**

Remove item 1 ("Benchmark vision models against actual blueprint images") since it's now done. Renumber remaining items.

- [ ] **Step 5: Commit**

```bash
git add docs/findings.md
git commit -m "Update findings with vision model benchmark results"
```
