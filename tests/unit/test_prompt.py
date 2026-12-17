from types import SimpleNamespace

import pytest

from knowledge_assistant.generation.prompt import build_prompt


def make_chunk(**overrides):
    values = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "document_content_hash": "hash-1",
        "content_hash": "hash-2",
        "source_url": "https://docs.python.org/3/tutorial/errors.html",
        "title": "Errors and Exceptions",
        "chunk_index": 0,
        "text": "Use try and except to handle exceptions.",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_prompt_assigns_source_labels():
    prompt, source_map = build_prompt(
        "How do I handle exceptions?",
        [make_chunk()],
    )

    assert "[S1]" in prompt
    assert "Use try and except" in prompt
    assert "two to four concise sentences" in prompt
    assert source_map == {"S1": "https://docs.python.org/3/tutorial/errors.html"}


def test_build_prompt_rejects_empty_question():
    with pytest.raises(ValueError):
        build_prompt("  ", [])


def test_build_prompt_handles_no_evidence():
    prompt, source_map = build_prompt("What is this?", [])

    assert "No evidence was retrieved" in prompt
    assert source_map == {}
