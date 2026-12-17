
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True)
class ValidatedCitations:
    source_ids: list[str]
    source_urls: list[str]
    invalid_source_ids: list[str]


def validate_citations(
    answer: str,
    source_map: Mapping[str, str],
) -> ValidatedCitations:
    mentioned_ids = list(dict.fromkeys(CITATION_PATTERN.findall(answer)))

    valid_ids = [source_id for source_id in mentioned_ids if source_id in source_map]
    invalid_ids = [
        source_id for source_id in mentioned_ids if source_id not in source_map
    ]

    return ValidatedCitations(
        source_ids=valid_ids,
        source_urls=list(dict.fromkeys(source_map[source_id] for source_id in valid_ids)),
        invalid_source_ids=invalid_ids,
    )
