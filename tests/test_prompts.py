from joist_llm.prompts.loader import load_prompt, render_prompt


def test_load_prompt_returns_template_string():
    template = load_prompt("parse_document")
    assert "{text}" in template
    assert len(template) > 50


def test_render_prompt_substitutes_variables():
    template = load_prompt("parse_document")
    rendered = render_prompt("parse_document", text="some invoice text")
    assert "some invoice text" in rendered
    assert "{text}" not in rendered


def test_load_prompt_raises_on_missing():
    import pytest

    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_template")


def test_render_nl_query():
    rendered = render_prompt(
        "nl_query",
        question="How much does framing cost?",
        context="",
        retrieved="reference: framing runs $X/sqft",
    )
    assert "How much does framing cost?" in rendered
    assert "reference: framing runs $X/sqft" in rendered


def test_render_transform_data():
    rendered = render_prompt(
        "transform_data",
        text="2x4 studs, 100 pcs",
        schema='{"items": []}',
    )
    assert "2x4 studs" in rendered
