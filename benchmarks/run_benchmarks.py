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

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI
import requests
import yaml

OLLAMA_BASE_URL = "http://localhost:11434/v1"
PROMPTS_DIR = Path(__file__).parent / "prompts"
RESULTS_DIR = Path(__file__).parent / "results"
IMAGES_DIR = Path(__file__).parent / "images"

LARGE_MODELS = [
    "qwen2.5:32b",
    "mistral-small:24b",
    "deepseek-r1:32b",
]

SMALL_MODELS = [
    "qwen2.5:7b",
    "llama3.1:8b",
    "phi4:14b",
    "gemma3:12b",
    "deepseek-r1:7b",
    "gemma3:4b",
]

VISION_MODELS = [
    "llava:13b",
    "qwen2.5vl:7b",
    "gemma3:12b",
    "gemma3:4b",
]

ALL_MODELS = list(dict.fromkeys(LARGE_MODELS + SMALL_MODELS + VISION_MODELS))


@dataclass
class BenchmarkResult:
    model: str
    prompt_name: str
    time_to_first_token_ms: float
    total_time_ms: float
    total_tokens: int
    tokens_per_sec: float
    response: str
    quality_notes: str = ""
    error: str = ""


@dataclass
class BenchmarkRun:
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    results: list[dict] = field(default_factory=list)


def get_available_models(client: OpenAI) -> list[str]:
    """Return model names currently available in Ollama."""
    models = client.models.list()
    return [m.id for m in models.data]


def load_prompt(name: str) -> str:
    """Load a prompt file by name (without extension)."""
    txt_path = PROMPTS_DIR / f"{name}.txt"
    if txt_path.exists():
        return txt_path.read_text().strip()
    json_path = PROMPTS_DIR / f"{name}.json"
    if json_path.exists():
        return json_path.read_text().strip()
    raise FileNotFoundError(f"No prompt file found for: {name}")


def encode_image_base64(image_path: Path) -> str:
    """Encode an image file to base64 string."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def load_manifest(manifest_path: Path | None = None) -> list[dict]:
    """Load the vision benchmark image manifest."""
    path = manifest_path or (IMAGES_DIR / "manifest.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    data = yaml.safe_load(path.read_text())
    return data.get("images", [])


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
                        print(f"\n    Q: {q['question'][:60]}...", end=" ", flush=True)
                        prompt_text = qa_template.replace("{question}", q["question"])
                        result = run_vision_benchmark(
                            client,
                            model,
                            image_path,
                            f"qa_{entry['file']}",
                            prompt_text,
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
                    client,
                    model,
                    image_path,
                    f"{ptype}_{entry['file']}",
                    prompt_text,
                )
                run.results.append(asdict(result))

                if result.error:
                    print(f"ERROR: {result.error}")
                else:
                    print(
                        f"TTFT: {result.time_to_first_token_ms}ms, Tok/s: {result.tokens_per_sec}"
                    )

                    # Auto-score extraction and schedule prompts
                    if ptype == "extract" and "extract_expected" in entry:
                        score = score_extraction(result.response, entry["extract_expected"])
                        print(
                            f"    Score: {score['score']} (JSON: {score['valid_json']}, "
                            f"names: {score['expected_names_matched']}/{score['expected_names_total']})"
                        )
                    elif ptype == "schedule" and "schedule_expected" in entry:
                        score = score_extraction(result.response, entry["schedule_expected"])
                        print(f"    Score: {score['score']} (JSON: {score['valid_json']})")

    return run


def run_single_benchmark_native(
    model: str,
    prompt_name: str,
    prompt_text: str,
    *,
    think: bool | None = True,
    system_prompt: str | None = None,
    base_url: str = "http://localhost:11434",
) -> BenchmarkResult:
    """Run a benchmark using the native Ollama API.

    think=None omits the ``think`` field entirely (for models that reject it).
    think=True/False includes it (qwen3 family honors this; others may 400).
    """
    first_token_time = None
    tokens = []

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt_text})

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0.1},
    }
    if think is not None:
        payload["think"] = think

    start = time.perf_counter()
    try:
        resp = requests.post(f"{base_url}/api/chat", json=payload, stream=True)
        resp.raise_for_status()

        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            content = data.get("message", {}).get("content", "")
            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                tokens.append(content)

        end = time.perf_counter()
        total_time_ms = (end - start) * 1000
        ttft_ms = (first_token_time - start) * 1000 if first_token_time else total_time_ms
        response_text = "".join(tokens)
        total_tokens = len(tokens)
        tps = total_tokens / (end - (first_token_time or start)) if first_token_time else 0

        return BenchmarkResult(
            model=model,
            prompt_name=prompt_name,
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
            prompt_name=prompt_name,
            time_to_first_token_ms=0,
            total_time_ms=round((end - start) * 1000, 1),
            total_tokens=0,
            tokens_per_sec=0,
            response="",
            error=str(e),
        )


def run_single_benchmark(
    client: OpenAI,
    model: str,
    prompt_name: str,
    prompt_text: str,
) -> BenchmarkResult:
    """Run a single model+prompt benchmark with streaming to measure TTFT."""
    first_token_time = None
    tokens = []
    start = time.perf_counter()

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt_text}],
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
            prompt_name=prompt_name,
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
            prompt_name=prompt_name,
            time_to_first_token_ms=0,
            total_time_ms=round((end - start) * 1000, 1),
            total_tokens=0,
            tokens_per_sec=0,
            response="",
            error=str(e),
        )


def run_chat_benchmark(
    client: OpenAI,
    model: str,
) -> BenchmarkResult:
    """Run the multi-turn chat benchmark."""
    chat_data = json.loads(load_prompt("chat_multiturn"))
    messages = [{"role": "system", "content": chat_data["system"]}]
    all_responses = []
    total_start = time.perf_counter()
    first_token_time = None

    for turn in chat_data["turns"]:
        messages.append({"role": "user", "content": turn["user"]})
        tokens = []
        turn_start = time.perf_counter()

        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.3,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                tokens.append(chunk.choices[0].delta.content)

        response_text = "".join(tokens)
        messages.append({"role": "assistant", "content": response_text})
        all_responses.append(
            f"[Turn {len(all_responses) + 1}] {response_text[:200]}..."
            if len(response_text) > 200
            else f"[Turn {len(all_responses) + 1}] {response_text}"
        )

    total_end = time.perf_counter()
    total_ms = (total_end - total_start) * 1000
    ttft_ms = (first_token_time - total_start) * 1000 if first_token_time else total_ms

    return BenchmarkResult(
        model=model,
        prompt_name="chat_multiturn",
        time_to_first_token_ms=round(ttft_ms, 1),
        total_time_ms=round(total_ms, 1),
        total_tokens=sum(len(r) for r in all_responses),
        tokens_per_sec=0,  # not meaningful for multi-turn
        response="\n\n".join(all_responses),
    )


def run_benchmarks(
    models: list[str] | None = None,
    prompt_filter: str | None = None,
    *,
    no_think: bool = False,
    system_prompt: str | None = None,
) -> BenchmarkRun:
    """Run benchmarks across models and prompts."""
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    available = get_available_models(client)

    target_models = models or ALL_MODELS
    target_models = [m for m in target_models if m in available]

    if not target_models:
        print(f"No target models available. Available: {available}")
        return BenchmarkRun()

    print(f"Models to benchmark: {target_models}")
    if no_think:
        print("  think=false (native Ollama API)")
    if system_prompt:
        print(f"  system: {system_prompt[:80]}")

    construction_prompts = ["material_list", "invoice_extract", "cost_estimate", "supplier_quote"]
    coding_prompts = ["code_function", "code_bugfix", "code_refactor", "code_explain"]
    text_prompts = construction_prompts + coding_prompts
    if prompt_filter:
        text_prompts = [p for p in text_prompts if prompt_filter in p]

    run = BenchmarkRun()

    for model in target_models:
        print(f"\n{'=' * 60}")
        print(f"Model: {model}")
        print(f"{'=' * 60}")

        for prompt_name in text_prompts:
            print(f"  Prompt: {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)

            if no_think:
                result = run_single_benchmark_native(
                    model,
                    prompt_name,
                    prompt_text,
                    think=False,
                    system_prompt=system_prompt,
                )
            else:
                result = run_single_benchmark(client, model, prompt_name, prompt_text)

            run.results.append(asdict(result))

            if result.error:
                print(f"ERROR: {result.error}")
            else:
                print(
                    f"TTFT: {result.time_to_first_token_ms}ms, "
                    f"Total: {result.total_time_ms}ms, "
                    f"Tokens/s: {result.tokens_per_sec}"
                )

        if not prompt_filter or "chat" in prompt_filter:
            print(f"  Prompt: chat_multiturn...", end=" ", flush=True)
            result = run_chat_benchmark(client, model)
            run.results.append(asdict(result))
            print(f"Total: {result.total_time_ms}ms (3 turns)")

    return run


CLEANUP_PROMPTS = [
    "cleanup_dead_code",
    "cleanup_slop_detection",
    "cleanup_dedup_judgment",
    "cleanup_type_inference",
    "cleanup_error_audit",
    "cleanup_type_consolidation_bench",
    "cleanup_cycle_break_bench",
]

CLEANUP_CANDIDATES = [
    "qwen3:30b-a3b",
    "mistral-small:24b",
    "qwen2.5:32b",
    "qwen2.5-coder:32b",
    "codestral:22b",
]


def _extract_json_object(text: str) -> dict | None:
    """Best-effort JSON object extraction from a model response.

    Models sometimes wrap JSON in markdown fences, prefix it with reasoning,
    or emit `<think>` blocks. This tries the raw text first, then strips
    common noise and retries.
    """
    if not text:
        return None
    for candidate in (text, text.strip()):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    import re

    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except (json.JSONDecodeError, TypeError):
            pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except (json.JSONDecodeError, TypeError):
            pass

    return None


def _score_dead_code(resp: dict | None, gold: dict) -> dict:
    if not resp or "verdict" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    v = str(resp.get("verdict", "")).upper()
    rules = gold["scoring"]
    if v in rules.get("correct", []):
        score = 1.0
    elif v in rules.get("acceptable", []):
        score = 0.6
    elif v in rules.get("wrong", []):
        score = 0.0
    else:
        score = 0.0
    return {"score": score, "format_ok": True, "correct": score == 1.0, "verdict": v}


def _score_slop(resp: dict | None, gold: dict) -> dict:
    if not resp or "slop_lines" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    try:
        returned = {int(x) for x in resp["slop_lines"]}
    except (TypeError, ValueError):
        return {"score": 0.0, "format_ok": False, "correct": False}
    gold_set = set(gold["scoring"]["gold_set"])
    acceptable = set(gold["scoring"].get("acceptable_extras", []))
    true_positives = len(returned & gold_set)
    false_positives = len(returned - gold_set - acceptable)
    precision = true_positives / max(len(returned - acceptable), 1) if (returned - acceptable) else 1.0
    recall = true_positives / max(len(gold_set), 1)
    f1 = (
        (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    )
    penalty = 0.15 * false_positives
    score = max(0.0, f1 - penalty)
    return {
        "score": score,
        "format_ok": True,
        "correct": returned == gold_set,
        "returned": sorted(returned),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
    }


def _score_dedup(resp: dict | None, gold: dict) -> dict:
    if not resp or "verdict" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    v = str(resp.get("verdict", "")).upper()
    rules = gold["scoring"]
    if v in rules.get("correct", []):
        score = 1.0
    elif v in rules.get("wrong", []):
        score = 0.0
    else:
        score = 0.0
    return {"score": score, "format_ok": True, "correct": score == 1.0, "verdict": v}


def _score_type_inference(resp: dict | None, gold: dict) -> dict:
    if not resp or "verdict" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    v = str(resp.get("verdict", "")).upper()
    correct_verdict = gold["scoring"]["correct_verdict"]
    gold_fields = set(gold["scoring"]["gold_fields"])

    verdict_score = 0.5 if v == correct_verdict else 0.0

    field_recall = 0.0
    hallucination_penalty = 0.0
    returned_fields: set[str] = set()
    if v == "STRENGTHEN":
        raw = resp.get("inferred_fields", [])
        if isinstance(raw, list):
            returned_fields = {str(x) for x in raw}
            field_recall = len(returned_fields & gold_fields) / max(len(gold_fields), 1)
            extras = returned_fields - gold_fields
            hallucination_penalty = min(0.2, 0.07 * len(extras))

    score = verdict_score + (0.3 * field_recall) + (0.2 - hallucination_penalty if v == correct_verdict else 0.0)
    score = max(0.0, min(1.0, score))
    return {
        "score": score,
        "format_ok": True,
        "correct": v == correct_verdict and returned_fields == gold_fields,
        "verdict": v,
        "fields_returned": sorted(returned_fields),
        "field_recall": round(field_recall, 2),
    }


def _score_error_audit(resp: dict | None, gold: dict) -> dict:
    if not resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    expected = {k: gold["expected"][k] for k in ("A", "B", "C")}
    returned = {k: str(resp.get(k, "")).upper() for k in ("A", "B", "C")}
    if not all(returned[k] in ("REMOVE", "KEEP") for k in ("A", "B", "C")):
        return {"score": 0.0, "format_ok": False, "correct": False, "returned": returned}
    matches = sum(1 for k in ("A", "B", "C") if returned[k] == expected[k])
    return {
        "score": matches / 3.0,
        "format_ok": True,
        "correct": matches == 3,
        "returned": returned,
        "expected": expected,
    }


def _score_type_consolidation(resp: dict | None, gold: dict) -> dict:
    if not resp or "verdict" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    v = str(resp.get("verdict", "")).upper()
    rules = gold["scoring"]
    if v in rules.get("correct", []):
        score = 1.0
    elif v in rules.get("wrong", []):
        score = 0.0
    else:
        score = 0.0
    return {"score": score, "format_ok": True, "correct": score == 1.0, "verdict": v}


def _score_cycle_break(resp: dict | None, gold: dict) -> dict:
    if not resp or "verdict" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    v = str(resp.get("verdict", "")).upper()
    correct_verdict = gold["scoring"]["correct_verdict"]
    gold_symbol = gold["scoring"]["gold_symbol"]

    verdict_ok = v == correct_verdict
    verdict_score = 0.6 if verdict_ok else 0.0

    symbol_score = 0.0
    target_score = 0.0
    symbols_returned: list[str] = []
    target_returned = None
    if verdict_ok:
        raw_syms = resp.get("extract_symbols", [])
        if isinstance(raw_syms, list):
            symbols_returned = [str(s) for s in raw_syms]
            if any(gold_symbol == s or gold_symbol in s for s in symbols_returned):
                symbol_score = 0.3
        target_returned = resp.get("extract_target")
        if isinstance(target_returned, str) and target_returned.strip():
            target_score = 0.1

    score = verdict_score + symbol_score + target_score
    correct = verdict_ok and symbol_score > 0 and target_score > 0
    return {
        "score": score,
        "format_ok": True,
        "correct": correct,
        "verdict": v,
        "symbols": symbols_returned,
        "target": target_returned,
    }


CLEANUP_SCORERS = {
    "cleanup_dead_code": _score_dead_code,
    "cleanup_slop_detection": _score_slop,
    "cleanup_dedup_judgment": _score_dedup,
    "cleanup_type_inference": _score_type_inference,
    "cleanup_error_audit": _score_error_audit,
    "cleanup_type_consolidation_bench": _score_type_consolidation,
    "cleanup_cycle_break_bench": _score_cycle_break,
}


# ---------------------------------------------------------------------------
# Reasoning suite — tests chain-of-thought on multi-step problems.
# Designed to give reasoning models (QwQ, DeepSeek-R1 distills) room to show
# value that the cleanup suite couldn't surface (which hit a judgment ceiling).
# ---------------------------------------------------------------------------

REASONING_PROMPTS = [
    "reasoning_bid_arithmetic",
    "reasoning_stack_trace",
    "reasoning_regex_inversion",
    "reasoning_off_by_one",
    "reasoning_code_path",
]


def _score_reasoning_bid_arithmetic(resp: dict | None, gold: dict) -> dict:
    if not resp or "crew_hours" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    try:
        val = float(resp["crew_hours"])
    except (TypeError, ValueError):
        return {"score": 0.0, "format_ok": False, "correct": False}
    gold_value = float(gold["scoring"]["gold_value"])
    tol = float(gold["scoring"].get("tolerance_abs", 0.1))
    if abs(val - gold_value) <= tol:
        return {"score": 1.0, "format_ok": True, "correct": True, "returned": val}
    for band in gold["scoring"].get("partial_credit", []):
        if abs(val - float(band["value"])) <= tol:
            return {
                "score": float(band["score"]),
                "format_ok": True,
                "correct": False,
                "returned": val,
                "partial_label": band.get("label", ""),
            }
    return {"score": 0.0, "format_ok": True, "correct": False, "returned": val}


def _score_reasoning_stack_trace(resp: dict | None, gold: dict) -> dict:
    if not resp or "correct_fix" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    choice = str(resp.get("correct_fix", "")).strip().upper()
    correct = gold["scoring"]["correct"]
    if choice == correct:
        return {"score": 1.0, "format_ok": True, "correct": True, "choice": choice}
    if choice in gold["scoring"].get("wrong", []):
        return {"score": 0.0, "format_ok": True, "correct": False, "choice": choice}
    return {"score": 0.0, "format_ok": False, "correct": False, "choice": choice}


def _score_reasoning_regex_inversion(resp: dict | None, gold: dict) -> dict:
    if not resp or "regex" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    pattern = resp.get("regex")
    if not isinstance(pattern, str) or not pattern:
        return {"score": 0.0, "format_ok": False, "correct": False}
    try:
        compiled = re.compile(pattern)
    except re.error as e:
        return {
            "score": 0.0,
            "format_ok": False,
            "correct": False,
            "regex": pattern,
            "error": f"compile: {e}",
        }
    positives = gold["scoring"]["positives"]
    negatives = gold["scoring"]["negatives"]
    pos_hits = [s for s in positives if compiled.fullmatch(s)]
    neg_rejects = [s for s in negatives if not compiled.fullmatch(s)]
    correct_count = len(pos_hits) + len(neg_rejects)
    total = len(positives) + len(negatives)
    return {
        "score": correct_count / total,
        "format_ok": True,
        "correct": correct_count == total,
        "regex": pattern,
        "pos_hit": len(pos_hits),
        "pos_total": len(positives),
        "neg_reject": len(neg_rejects),
        "neg_total": len(negatives),
    }


def _score_reasoning_off_by_one(resp: dict | None, gold: dict) -> dict:
    if not resp or "bug_line" not in resp or "fix" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    try:
        line = int(resp["bug_line"])
    except (TypeError, ValueError):
        return {"score": 0.0, "format_ok": False, "correct": False}
    fix = str(resp.get("fix", ""))
    gold_line = int(gold["scoring"]["gold_line"])
    needles = gold["scoring"].get("fix_must_contain", [])
    must_return = gold["scoring"].get("fix_must_mention_return", True)

    line_ok = line == gold_line
    fix_has_needle = any(n in fix for n in needles)
    fix_has_return = ("return" in fix) if must_return else True
    fix_ok = fix_has_needle and fix_has_return

    score = (0.5 if line_ok else 0.0) + (0.5 if fix_ok else 0.0)
    return {
        "score": score,
        "format_ok": True,
        "correct": line_ok and fix_ok,
        "bug_line": line,
        "fix": fix,
        "line_ok": line_ok,
        "fix_ok": fix_ok,
    }


def _score_reasoning_code_path(resp: dict | None, gold: dict) -> dict:
    if not resp or "inputs" not in resp:
        return {"score": 0.0, "format_ok": False, "correct": False}
    inputs = resp.get("inputs")
    if not isinstance(inputs, dict):
        return {"score": 0.0, "format_ok": False, "correct": False}
    grade = inputs.get("lumber_grade")
    spacing = inputs.get("spacing_in")
    load = inputs.get("load_psf")
    if not isinstance(grade, str):
        return {"score": 0.0, "format_ok": False, "correct": False, "inputs": inputs}
    try:
        spacing_f = float(spacing)
        load_f = float(load)
    except (TypeError, ValueError):
        return {"score": 0.0, "format_ok": False, "correct": False, "inputs": inputs}
    if not (math.isfinite(spacing_f) and math.isfinite(load_f)):
        return {"score": 0.0, "format_ok": True, "correct": False, "inputs": inputs}

    try:
        _max_span_reference(grade, spacing_f, load_f)
        return {"score": 0.0, "format_ok": True, "correct": False, "inputs": inputs, "hit": "no exception"}
    except RuntimeError as e:
        msg_ok = gold["scoring"].get("target_message_substring", "") in str(e)
        return {
            "score": 1.0 if msg_ok else 0.0,
            "format_ok": True,
            "correct": msg_ok,
            "inputs": inputs,
            "raised": str(e),
        }
    except Exception as e:
        return {
            "score": 0.0,
            "format_ok": True,
            "correct": False,
            "inputs": inputs,
            "hit": type(e).__name__,
            "raised": str(e),
        }


def _max_span_reference(lumber_grade: str, spacing_in: float, load_psf: float) -> float:
    """Reference copy of the function from reasoning_code_path.txt.

    Kept in sync with the prompt so the scorer actually executes the same
    branching logic the model was asked to reason about.
    """
    if lumber_grade == "SPF":
        if spacing_in == 16.0:
            return 14.5 if load_psf <= 40 else 12.0
        elif spacing_in == 24.0:
            return 12.0 if load_psf <= 40 else 10.0
        else:
            raise ValueError(f"spacing {spacing_in} not supported")
    elif lumber_grade == "DF":
        if spacing_in in (16.0, 24.0):
            return 16.0 if load_psf <= 40 else 13.0
        else:
            raise ValueError(f"spacing {spacing_in} not supported")
    elif lumber_grade == "SYP":
        base = 15.5 if spacing_in == 16.0 else 13.0
        return base * (40 / load_psf) ** 0.5
    else:
        raise RuntimeError(f"unsupported lumber grade: {lumber_grade}")


REASONING_SCORERS = {
    "reasoning_bid_arithmetic": _score_reasoning_bid_arithmetic,
    "reasoning_stack_trace": _score_reasoning_stack_trace,
    "reasoning_regex_inversion": _score_reasoning_regex_inversion,
    "reasoning_off_by_one": _score_reasoning_off_by_one,
    "reasoning_code_path": _score_reasoning_code_path,
}


def run_cleanup_benchmarks(
    models: list[str] | None = None,
    *,
    use_native_api: bool = True,
) -> dict:
    """Run the 5-prompt cleanup suite across candidate models and score each run.

    Returns a dict with per-(model, prompt) results plus a composite leaderboard.
    """
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    available = get_available_models(client)

    target_models = models or CLEANUP_CANDIDATES
    target_models = [m for m in target_models if m in available]
    if not target_models:
        print(f"No cleanup candidates available. Have: {available}")
        return {"results": [], "leaderboard": []}

    gold_path = PROMPTS_DIR / "cleanup_gold.json"
    gold_data = json.loads(gold_path.read_text())

    print(f"Cleanup-suite models: {target_models}")
    print(f"Prompts: {CLEANUP_PROMPTS}")
    print(f"Native API: {use_native_api} (sends think=false for qwen3 + no_think system)")

    system_prompt_for_qwen3 = "/no_think You must return ONLY a single JSON object. No explanation, no markdown."

    all_results: list[dict] = []

    for model in target_models:
        print(f"\n{'=' * 60}\nModel: {model}\n{'=' * 60}")
        uses_think = "qwen3" in model.lower()
        system = system_prompt_for_qwen3 if uses_think else None

        for prompt_name in CLEANUP_PROMPTS:
            print(f"  {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)

            if use_native_api:
                result = run_single_benchmark_native(
                    model,
                    prompt_name,
                    prompt_text,
                    think=False if uses_think else None,
                    system_prompt=system,
                )
            else:
                result = run_single_benchmark(client, model, prompt_name, prompt_text)

            parsed = _extract_json_object(result.response)
            scorer = CLEANUP_SCORERS[prompt_name]
            score_info = scorer(parsed, gold_data[prompt_name])
            weight = gold_data[prompt_name]["scoring"].get("weight", 1.0)

            all_results.append(
                {
                    "model": model,
                    "prompt": prompt_name,
                    "ttft_ms": result.time_to_first_token_ms,
                    "total_ms": result.total_time_ms,
                    "tok_per_sec": result.tokens_per_sec,
                    "tokens": result.total_tokens,
                    "format_ok": score_info["format_ok"],
                    "correct": score_info["correct"],
                    "raw_score": round(score_info["score"], 3),
                    "weighted": round(score_info["score"] * weight, 3),
                    "weight": weight,
                    "detail": {k: v for k, v in score_info.items() if k not in ("score", "format_ok", "correct")},
                    "error": result.error,
                }
            )

            status = "OK" if score_info["correct"] else ("PARTIAL" if score_info["score"] > 0 else "WRONG")
            fmt = "json" if score_info["format_ok"] else "!json"
            print(
                f"{status} score={score_info['score']:.2f} [{fmt}] "
                f"TTFT={result.time_to_first_token_ms:.0f}ms tps={result.tokens_per_sec:.1f}"
            )

    totals: dict[str, dict] = {}
    for r in all_results:
        m = r["model"]
        bucket = totals.setdefault(
            m,
            {
                "model": m,
                "total_weighted": 0.0,
                "max_weighted": 0.0,
                "format_ok_count": 0,
                "correct_count": 0,
                "total_ms_sum": 0.0,
                "tps_samples": [],
                "prompts": 0,
            },
        )
        bucket["total_weighted"] += r["weighted"]
        bucket["max_weighted"] += r["weight"]
        bucket["format_ok_count"] += int(r["format_ok"])
        bucket["correct_count"] += int(r["correct"])
        bucket["total_ms_sum"] += r["total_ms"]
        if r["tok_per_sec"] > 0:
            bucket["tps_samples"].append(r["tok_per_sec"])
        bucket["prompts"] += 1

    leaderboard = []
    for m, b in totals.items():
        accuracy = b["total_weighted"] / b["max_weighted"] if b["max_weighted"] else 0.0
        avg_tps = sum(b["tps_samples"]) / len(b["tps_samples"]) if b["tps_samples"] else 0.0
        leaderboard.append(
            {
                "model": m,
                "accuracy": round(accuracy, 3),
                "format_ok": f"{b['format_ok_count']}/{b['prompts']}",
                "fully_correct": f"{b['correct_count']}/{b['prompts']}",
                "total_ms": round(b["total_ms_sum"], 0),
                "avg_tok_per_sec": round(avg_tps, 1),
            }
        )
    leaderboard.sort(key=lambda r: (-r["accuracy"], r["total_ms"]))

    return {"results": all_results, "leaderboard": leaderboard}


def print_cleanup_leaderboard(data: dict) -> None:
    board = data.get("leaderboard", [])
    if not board:
        return
    print(f"\n{'=' * 90}\nCLEANUP-SUITE LEADERBOARD (sorted by accuracy, tiebreak total_ms)\n{'=' * 90}")
    print(
        f"{'Rank':<5} {'Model':<22} {'Accuracy':>9} {'Format':>8} {'Correct':>8} {'Total(s)':>10} {'Avg tok/s':>10}"
    )
    print("-" * 90)
    for i, row in enumerate(board, 1):
        print(
            f"{i:<5} {row['model']:<22} {row['accuracy']:>9.3f} "
            f"{row['format_ok']:>8} {row['fully_correct']:>8} "
            f"{row['total_ms']/1000:>10.1f} {row['avg_tok_per_sec']:>10.1f}"
        )


def save_results(run: BenchmarkRun, prefix: str = "benchmark") -> Path:
    """Save benchmark results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{prefix}-{ts}.json"
    path.write_text(json.dumps(asdict(run), indent=2))
    return path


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
    parser.add_argument(
        "--dpi", type=int, default=200, help="DPI for PDF conversion (default 200)"
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Disable thinking mode via native Ollama API (for qwen3 models)",
    )
    parser.add_argument(
        "--system", help="System prompt to prepend to all requests (native API only)"
    )
    parser.add_argument(
        "--cleanup-suite",
        action="store_true",
        help="Run the 5-prompt cleanup benchmark suite across CLEANUP_CANDIDATES (or --model)",
    )
    args = parser.parse_args()

    if args.convert:
        if not all([args.pdf, args.page, args.output]):
            parser.error("--convert requires --pdf, --page, and --output")
        out = convert_pdf_page(Path(args.pdf), args.page, Path(args.output), dpi=args.dpi)
        print(f"Saved: {out}")
        return

    models = [args.model] if args.model else None

    if args.cleanup_suite:
        data = run_cleanup_benchmarks(models=models)
        if data["results"]:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = RESULTS_DIR / f"cleanup-suite-{ts}.json"
            path.write_text(json.dumps(data, indent=2))
            print_cleanup_leaderboard(data)
            print(f"\nCleanup suite results saved to: {path}")
        else:
            print("No cleanup results generated.")
        return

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
        text_run = run_benchmarks(
            models=models,
            prompt_filter=args.prompt,
            no_think=args.no_think,
            system_prompt=args.system,
        )
        if text_run.results:
            path = save_results(text_run)
            print_summary(text_run)
            print(f"\nText results saved to: {path}")
        else:
            print("No text results generated.")


if __name__ == "__main__":
    main()
