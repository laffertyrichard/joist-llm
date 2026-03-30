from __future__ import annotations

import base64
from pathlib import Path

import pytest
import yaml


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
        return (
            signature + chunk(b"IHDR", ihdr_data) + chunk(b"IDAT", idat_data) + chunk(b"IEND", b"")
        )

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


def test_convert_pdf_page_missing_file() -> None:
    from benchmarks.run_benchmarks import convert_pdf_page

    with pytest.raises(FileNotFoundError):
        convert_pdf_page(Path("/nonexistent.pdf"), page=1, output=Path("/tmp/out.png"))
