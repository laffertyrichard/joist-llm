# Vision Model Benchmark Design

Extend the existing benchmark runner to evaluate local vision models against real construction blueprint images. This fills the gap identified in findings.md: "Vision: Not benchmarked. Needs actual blueprint images."

## Goals

- Benchmark vision models (llava:13b, qwen2.5vl:7b, gemma3:12b, gemma3:4b) against real Nackard project blueprints
- Measure the same performance metrics as text benchmarks (TTFT, throughput, total time)
- Evaluate output quality with automated rubrics for structured extraction and manual review for description/Q&A
- Curate a small focused test set (4-6 pages) covering distinct drawing types
- Produce a findings update with vision model recommendations for the Joist platform

## Architecture

### Data Flow

```
blueprints/*.pdf
  -> pdf2image (poppler) -> benchmarks/images/*.png (curated set)
  -> base64 encode + multimodal message
  -> Ollama /v1/chat/completions (image_url content block)
  -> timing metrics + quality scoring
  -> benchmarks/results/vision-benchmark-*.json
  -> summary table (terminal)
```

### Integration Approach

Extend `benchmarks/run_benchmarks.py` with a `--vision` flag. Vision logic lives in focused helper functions within the same file. The existing text benchmark path is unchanged — no `--vision` flag runs text benchmarks as before.

Ollama's OpenAI-compatible API supports `image_url` content blocks with base64 data URIs. The existing `openai` client library handles this — no new API client needed.

## Curated Test Set

4-6 pages hand-picked from the two Nackard PDFs, stored as PNGs in `benchmarks/images/`:

| Image | Sheet Type | Source PDF | Purpose |
|---|---|---|---|
| floor_plan_level1.png | Floor plan | Drawing Set | Room extraction, spatial Q&A |
| elevation_east.png | Elevation | Drawing Set | Description, material identification |
| building_section.png | Building section | CD set | Dimension reading, assembly identification |
| wall_detail.png | Wall detail | CD set | Material callout extraction |
| door_schedule.png | Schedule | Drawing Set or CD | Table/schedule parsing |
| title_sheet.png | Title sheet | Drawing Set | General description, project info extraction |

Pages will be selected after installing poppler and reviewing the actual PDF contents. The table above is the target composition — actual page numbers TBD.

### Image Metadata: manifest.yaml

Each image gets a metadata entry defining its source, expected content, and scoring criteria:

```yaml
# benchmarks/images/manifest.yaml
images:
  - file: floor_plan_level1.png
    source: "11.10.25_Drawing Set_Nackard.pdf"
    page: 3  # TBD after reviewing PDF
    sheet_type: floor_plan
    description_hints:
      - "Level 1 floor plan"
      - "architectural plan view"
    extract_prompt: "Extract all room names, numbers, and dimensions visible in this floor plan."
    extract_expected:
      rooms_min_count: 5
      expected_rooms: ["Lobby", "Office", "Restroom"]  # TBD after reviewing
    qa_questions:
      - question: "What is the overall building width?"
        expected_contains: ["feet", "ft", "'"]
      - question: "How many restrooms are shown?"
        expected_answer: "2"  # TBD after reviewing
```

Expected values are filled in after curating the images from the actual blueprints.

## Prompt Types

Each image is tested with up to four prompt types depending on sheet type:

### 1. Describe (all sheet types)

```
Describe this construction drawing. Identify the drawing type (floor plan, elevation,
section, detail, schedule), list the major elements visible, and note any text labels
or dimensions you can read.
```

**Scoring:** Manual review. Did it correctly identify drawing type? Catch major elements? Read text labels accurately?

### 2. Extract — JSON mode (floor plans, details, schedules)

Prompt varies by sheet type. Example for floor plan:

```
Extract all room names, room numbers, and dimensions visible in this floor plan.
Return JSON: {"rooms": [{"name": "", "number": "", "dimensions": ""}]}
```

**Scoring:** Automated rubric.
- Valid JSON returned?
- Contains expected room names from manifest?
- Count >= expected minimum?
- Dimensions are plausible strings (contain numbers and units)?

### 3. Targeted Q&A (all sheet types)

Questions are defined per-image in manifest.yaml. Examples:

- Floor plan: "What is the overall building width?"
- Section: "What is the floor-to-floor height shown?"
- Detail: "What material is specified for the exterior wall assembly?"

**Scoring:** Manual review. Answers saved in results JSON for later verification against actual drawings.

### 4. Schedule/Table Reading (schedule sheets only)

```
Extract the door schedule from this drawing. Return JSON:
{"doors": [{"mark": "", "width": "", "height": "", "type": "", "hardware": ""}]}
```

**Scoring:** Automated rubric.
- Valid JSON returned?
- Correct number of entries?
- Known door marks present?
- Values match expected from manifest?

## Quality Scoring

### Automated Rubric (extract and schedule prompts)

The scoring function checks each criterion from the manifest and produces a score:

```python
@dataclass
class QualityScore:
    valid_json: bool
    expected_fields_found: int
    expected_fields_total: int
    expected_values_matched: int
    expected_values_total: int
    score: float  # 0.0 - 1.0 composite
```

Score formula: `(0.3 * valid_json) + (0.35 * fields_found/fields_total) + (0.35 * values_matched/values_total)`

### Manual Review (describe and Q&A prompts)

Responses are saved in full in the results JSON. After a benchmark run, you review them against the actual drawings. A `quality_notes` field in BenchmarkResult is available for annotations.

## CLI Interface

```bash
# Vision benchmarks
python benchmarks/run_benchmarks.py --vision
python benchmarks/run_benchmarks.py --vision --model qwen2.5vl:7b
python benchmarks/run_benchmarks.py --vision --prompt describe

# PDF page conversion utility
python benchmarks/run_benchmarks.py --convert \
  --pdf "blueprints/11.10.25_Drawing Set_Nackard.pdf" \
  --page 3 \
  --output benchmarks/images/floor_plan_level1.png

# Run all benchmarks (text + vision)
python benchmarks/run_benchmarks.py --all

# Text-only (unchanged default)
python benchmarks/run_benchmarks.py
```

## Vision Models

Starting list (from existing `VISION_MODELS` in runner):

| Model | Size | Notes |
|---|---|---|
| llava:13b | ~8GB | Current config default, general-purpose vision |
| qwen2.5vl:7b | ~5GB | Qwen's vision-language model, strong on OCR |
| gemma3:12b | ~8GB | Already pulled, multimodal capable |
| gemma3:4b | ~3GB | Already pulled, smallest option |

All four fit in 64GB memory. Stretch goal: test larger models (llava:34b, qwen2.5vl:32b) if initial results warrant it.

## New Dependencies

### System

```bash
brew install poppler  # provides pdftoppm for PDF-to-image conversion
```

### Python (optional benchmark deps in pyproject.toml)

```
pdf2image   # Python wrapper for poppler
pyyaml      # Manifest parsing
```

## File Layout

```
benchmarks/
  run_benchmarks.py              # Modified: --vision, --convert, --all flags
  images/
    manifest.yaml                # Image metadata + rubric expectations
    floor_plan_level1.png        # Curated test images (4-6)
    elevation_east.png
    building_section.png
    wall_detail.png
    door_schedule.png
    title_sheet.png
  prompts/
    vision_describe.txt          # Describe prompt template
    vision_extract_floor.txt     # Extract prompt for floor plans
    vision_extract_detail.txt    # Extract prompt for details
    vision_qa.txt                # Q&A prompt template (question injected)
    vision_schedule.txt          # Schedule extraction template
  results/
    vision-benchmark-*.json      # Vision results (same structure + quality fields)
```

## Ollama Setup

```bash
# Start the server (killed previously)
ollama serve

# Pull vision models not yet available
ollama pull llava:13b
ollama pull qwen2.5vl:7b
# gemma3:12b and gemma3:4b already pulled from text benchmarks

# Verify
ollama list
ollama ps
```

## Success Criteria

1. All four vision models benchmarked against all curated images with all applicable prompt types
2. Performance metrics (TTFT, throughput, total time) captured for every model+image+prompt combination
3. Automated rubric scores generated for all extract and schedule prompts
4. Responses for describe and Q&A prompts saved for manual review
5. Findings document updated with vision model recommendations
6. A recommended `vision_model` setting for the Joist config
