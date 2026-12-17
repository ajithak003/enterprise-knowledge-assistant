from knowledge_assistant.citations.validator import validate_citations


def test_validates_known_source_labels():
    result = validate_citations(
        "Use try and except [S1].",
        {"S1": "https://docs.python.org/3/tutorial/errors.html"},
    )

    assert result.source_ids == ["S1"]
    assert result.source_urls == ["https://docs.python.org/3/tutorial/errors.html"]
    assert result.invalid_source_ids == []


def test_detects_unknown_source_labels():
    result = validate_citations(
        "This is supported by [S99].",
        {"S1": "https://docs.python.org/3/tutorial/errors.html"},
    )

    assert result.source_ids == []
    assert result.invalid_source_ids == ["S99"]


def test_duplicate_citations_are_deduplicated():
    result = validate_citations(
        "First [S1], then again [S1].",
        {"S1": "https://docs.python.org/3/tutorial/errors.html"},
    )

    assert result.source_ids == ["S1"]


def test_duplicate_source_urls_are_deduplicated_without_losing_source_ids():
    url = "https://docs.python.org/3/tutorial/errors.html"
    result = validate_citations(
        "See [S1] and [S2].",
        {"S1": url, "S2": url},
    )

    assert result.source_ids == ["S1", "S2"]
    assert result.source_urls == [url]
