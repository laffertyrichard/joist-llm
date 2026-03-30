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
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI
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

    text_prompts = ["material_list", "invoice_extract", "cost_estimate", "supplier_quote"]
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


if __name__ == "__main__":
    main()
