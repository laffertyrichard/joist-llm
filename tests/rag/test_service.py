from joist_llm.rag.service import format_context


def test_format_context_labels_each_hit_with_provenance():
    hits = [
        {"project": "2599R_b", "source_path": "/x/spec.md", "ordinal": 0,
         "text": "install new roof framing", "score": 0.1},
        {"project": "2513R_a", "source_path": "/y/proposal.md", "ordinal": 3,
         "text": "demolition of kitchen tile", "score": 0.4},
    ]
    block = format_context(hits)
    assert "[1]" in block and "[2]" in block
    assert "2599R_b" in block and "spec.md" in block
    assert "install new roof framing" in block


def test_format_context_empty_is_empty_string():
    assert format_context([]) == ""
