from types import SimpleNamespace
from typing import TypeVar

import pytest
from pydantic import BaseModel

from knowledge_assistant.generation.evaluator import (
    AnswerQualityEvaluation,
    python_code_examples_are_valid,
)
from knowledge_assistant.generation.generator import AnswerGenerator
from knowledge_assistant.generation.llm_client import LLMError
from knowledge_assistant.generation.llm_response import LLMAnswerDraft
from knowledge_assistant.generation.response import AnswerResponse

ModelT = TypeVar("ModelT", bound=BaseModel)


class FakeLLM:
    def __init__(
        self,
        draft: LLMAnswerDraft | list[LLMAnswerDraft],
        quality_evaluation: AnswerQualityEvaluation | list[AnswerQualityEvaluation] | None = None,
    ) -> None:
        self.drafts = draft if isinstance(draft, list) else [draft]
        default_evaluation = AnswerQualityEvaluation(
            evidence_sufficient=True,
            citations_supported=True,
            code_examples_valid=True,
        )
        if quality_evaluation is None:
            self.quality_evaluations = [default_evaluation]
        elif isinstance(quality_evaluation, list):
            self.quality_evaluations = quality_evaluation
        else:
            self.quality_evaluations = [quality_evaluation]
        self.call_count = 0
        self.draft_call_count = 0
        self.evaluation_call_count = 0
        self.last_prompt = None
        self.last_system = None

    def generate(self, prompt: str, system: str | None = None) -> str:
        raise AssertionError("AnswerGenerator should request a structured response.")

    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        system: str | None = None,
    ) -> ModelT:
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system = system

        if response_model is AnswerQualityEvaluation:
            self.evaluation_call_count += 1
            index = min(self.evaluation_call_count - 1, len(self.quality_evaluations) - 1)
            response = self.quality_evaluations[index]
        else:
            self.draft_call_count += 1
            index = min(self.draft_call_count - 1, len(self.drafts) - 1)
            response = self.drafts[index]

        return response_model.model_validate(response.model_dump())


def make_chunk(
    source_url: str = "https://docs.python.org/3/tutorial/errors.html",
    chunk_id: str = "chunk-1",
):
    return SimpleNamespace(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        document_content_hash="hash-1",
        content_hash="hash-2",
        source_url=source_url,
        title="Errors and Exceptions",
        chunk_index=0,
        text="Use try and except to handle exceptions.",
    )


def test_generator_retries_structured_only_citations_instead_of_inserting_them():
    llm = FakeLLM(
        [
            LLMAnswerDraft(
                answer="Use try and except to handle exceptions.",
                citation_ids=["S1"],
                abstained=False,
            ),
            LLMAnswerDraft(
                answer="Use try and except to handle exceptions [S1].",
                citation_ids=["S1"],
                abstained=False,
            ),
        ]
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert isinstance(result, AnswerResponse)
    assert result.answer == "Use try and except to handle exceptions."
    assert "[S1]" not in result.answer
    assert "[S1]" in llm.last_prompt
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert result.abstained is False
    assert result.abstention_reason is None
    assert llm.draft_call_count == 2


def test_generator_answers_basic_list_definition_from_supported_example():
    list_chunk = make_chunk(
        chunk_id="list-chunk",
    )
    list_chunk.text = (
        "A list comprehension consists of brackets containing an expression "
        "followed by a for clause. For example, "
        "squares = [x ** 2 for x in range(10)]."
    )
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="The evidence only discusses list comprehensions.",
            citation_ids=["S1"],
            abstained=False,
        ),
        quality_evaluation=AnswerQualityEvaluation(
            evidence_sufficient=False,
            citations_supported=True,
            code_examples_valid=True,
            reason="The evidence does not directly explain list definition.",
        ),
    )

    result = AnswerGenerator(llm).generate(
        "How do I define a list in Python?",
        [list_chunk],
    )

    assert result.abstained is False
    assert "squares = [x ** 2 for x in range(10)]" in result.answer
    assert "do not establish every alternative" in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]


def test_repair_missing_inline_citations_preserves_pydantic_draft_fields():
    draft = LLMAnswerDraft(
        answer="Use try and except to handle exceptions.",
        citation_ids=["S1", "S2"],
        abstained=False,
        abstention_reason=None,
    )

    repaired = AnswerGenerator._repair_missing_inline_citations(draft)

    assert repaired is not draft
    assert repaired.answer == (
        "Use try and except to handle exceptions. [S1] [S2]"
    )
    assert repaired.citation_ids == ["S1", "S2"]
    assert repaired.abstained is False
    assert repaired.abstention_reason is None


def test_generator_deduplicates_repeated_source_urls():
    url = "https://docs.python.org/3/tutorial/errors.html"
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="Use try and except to handle exceptions [S1][S2].",
            citation_ids=["S1", "S2"],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "How do I handle exceptions?",
        [make_chunk(url, "chunk-1"), make_chunk(url, "chunk-2")],
    )

    assert result.citations == [url]


def test_generator_strips_inline_labels_and_redundant_punctuation():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="Try the code. [S1]. If it fails, handle it [S2].",
            citation_ids=["S1", "S2"],
            abstained=False,
        )
    )

    result = AnswerGenerator(llm).generate(
        "How do I handle exceptions?",
        [make_chunk(), make_chunk(chunk_id="chunk-2")],
    )

    assert result.answer == "Try the code. If it fails, handle it."
    assert "[S1]" not in result.answer
    assert "[S2]" not in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]


def test_generator_drops_citation_attached_to_evidence_limitation():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer=(
                "Python handles exceptions with try and except clauses [S1]. "
                "The supplied passages do not establish company policy [S1]."
            ),
            citation_ids=["S1"],
            abstained=False,
        )
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert result.answer == (
        "Python handles exceptions with try and except clauses. "
        "The supplied passages do not establish company policy."
    )
    assert "[S1]" not in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]


def test_generator_removes_grouped_source_labels_from_evidence_limitation():
    answer = (
        "Python handles exceptions with try and except clauses, including OSError: [S1]. "
        "Our company's internal policy is not addressed in the provided evidence. "
        "[S1, S2]."
    )
    llm = FakeLLM(
        [
            LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
            LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
            LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        ]
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal policy.",
        [make_chunk(), make_chunk(chunk_id="chunk-2")],
    )

    assert result.abstained is False
    assert result.answer == (
        "Python handles exceptions with try and except clauses, including OSError. "
        "Our company's internal policy is not addressed in the provided evidence."
    )
    assert "[S" not in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]


def test_generator_resolves_inline_citations_when_ids_field_is_empty():
    url = "https://docs.python.org/3/tutorial/errors.html"
    llm = FakeLLM([
        LLMAnswerDraft(
            answer=(
                "Use try and except to handle exceptions [S1]. "
                "Multiple except clauses can handle different exceptions [S2]."
            ),
            citation_ids=[],
            abstained=False,
        ),
        LLMAnswerDraft(
            answer=(
                "Use try and except to handle exceptions [S1]. "
                "Multiple except clauses can handle different exceptions [S2]."
            ),
            citation_ids=["S1", "S2"],
            abstained=False,
        ),
    ])
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "How do I handle exceptions?",
        [make_chunk(chunk_id="chunk-1"), make_chunk(url, "chunk-2")],
    )

    assert result.citations == [url]
    assert result.abstained is False
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 1


def test_generator_fails_closed_for_unknown_source_ids():
    llm = FakeLLM(
        [
            LLMAnswerDraft(
                answer="The answer is 42.",
                citation_ids=["S99"],
                abstained=False,
            ),
            LLMAnswerDraft(
                answer="The answer is 42 [S99].",
                citation_ids=["S99"],
                abstained=False,
            ),
        ]
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("What is the answer?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.invalid_citations == ["S99"]
    assert "S99" not in result.answer
    assert result.abstention_reason == ("The generated response contained invalid citations.")


def test_generator_fails_closed_for_unknown_inline_source_ids():
    llm = FakeLLM(
        [
            LLMAnswerDraft(
                answer="The answer is 42 [S99].",
                citation_ids=[],
                abstained=False,
            ),
            LLMAnswerDraft(
                answer="The answer is 42 [S99].",
                citation_ids=["S99"],
                abstained=False,
            ),
        ]
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("What is the answer?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.invalid_citations == ["S99"]
    assert "S99" not in result.answer
    assert result.abstention_reason == ("The generated response contained invalid citations.")


def test_generator_rejects_claims_that_evaluator_finds_unsupported():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="The company's policy requires try and except [S1].",
            citation_ids=["S1"],
            abstained=False,
        ),
        quality_evaluation=AnswerQualityEvaluation(
            evidence_sufficient=False,
            citations_supported=False,
            code_examples_valid=True,
            unsupported_claims=["The company's policy requires try and except."],
            reason="The source is a Python tutorial, not company policy.",
        ),
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("What is our policy?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.evidence_sufficient is False
    assert result.quality_evaluation.citations_supported is False
    assert result.quality_evaluation.unsupported_claims == [
        "The company's policy requires try and except."
    ]
    assert result.abstention_reason == "The source is a Python tutorial, not company policy."


def test_generator_rejects_citations_that_do_not_support_claims():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="Use try and except to handle exceptions [S1].",
            citation_ids=["S1"],
            abstained=False,
        ),
        quality_evaluation=AnswerQualityEvaluation(
            evidence_sufficient=True,
            citations_supported=False,
            code_examples_valid=True,
            unsupported_claims=["The citation does not support this claim."],
            reason="The cited chunk is not relevant to the answer.",
        ),
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.citations_supported is False
    assert result.abstention_reason == "The cited chunk is not relevant to the answer."


def test_generator_rejects_malformed_python_code_examples():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer=(
                "Use this example [S1]:\n"
                "```python\n"
                "try:\n"
                "    raise ValueError()\n"
                "except ValueError:\n"
                "```"
            ),
            citation_ids=["S1"],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.code_examples_valid is False
    assert result.abstention_reason == "The answer contains an invalid or unsupported code example."


def test_generator_retries_with_prose_after_malformed_code_example():
    malformed = LLMAnswerDraft(
        answer="Use this example [S1]:\n```python\ntry:\n    pass",
        citation_ids=["S1"],
        abstained=False,
    )
    revised = LLMAnswerDraft(
        answer=(
            "Use a try clause for code that may raise an exception and an except clause "
            "to handle it [S1]."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [malformed, revised],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert result.abstained is False
    assert result.answer == (
        "Use a try clause for code that may raise an exception and an except clause "
        "to handle it."
    )
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 2


def test_generator_rejects_malformed_inline_python_code():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="Use `except RuntimeError, TypeError:` to handle both [S1].",
            citation_ids=["S1"],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do multiple except clauses work?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.code_examples_valid is False


def test_generator_rejects_unfenced_inline_python_example():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer=(
                "Example: try: x = 1 / 0 except ZeroDivisionError: print('error') "
                "else: print('ok') [S1]."
            ),
            citation_ids=["S1"],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.code_examples_valid is False


def test_python_code_validation_allows_prose_about_try_blocks():
    assert python_code_examples_are_valid("For example, a try block handles errors.")


def test_generator_repairs_unsupported_claim_in_partial_answer():
    initial = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The finally clause always runs [S1]. "
            "Our company's internal policy is not established by these passages."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    revised = LLMAnswerDraft(
        answer=(
            "Python uses try and except clauses to handle selected exceptions [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [initial, revised],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=False,
                code_examples_valid=True,
                unsupported_claims=["The source does not establish that finally always runs."],
                reason="The source does not establish that finally always runs.",
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "The finally clause always runs" not in result.answer
    assert "Python exception handling uses try and except clauses" in result.answer
    assert "internal policy is not established" in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.evidence_sufficient is True
    assert llm.draft_call_count == 1
    assert llm.evaluation_call_count == 2


def test_generator_relabels_supported_partial_answer_after_removing_final_claim():
    initial = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses. "
            "The supplied passages do not establish our company's internal policy. "
            "Our company's internal error-handling policy likely follows the standard "
            "Python approach [S1]."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    repaired = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [initial, repaired],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=False,
                code_examples_valid=True,
                unsupported_claims=[
                    "Our company's internal error-handling policy likely follows the standard Python approach."
                ],
                reason="The policy claim is not supported by the Python documentation.",
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "Python exception handling uses try and except clauses." in result.answer
    assert "do not establish our company's internal policy" in result.answer
    assert "likely follows" not in result.answer
    assert "[S1]" not in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 2


def test_generator_repairs_citations_missing_from_quality_retry():
    initial = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses. "
            "Our company's internal error-handling policy likely follows Python "
            "practices [S1]."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    uncited_repair = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    cited_repair = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [initial, uncited_repair, cited_repair],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=False,
                code_examples_valid=True,
                unsupported_claims=[
                    "Our company's internal error-handling policy likely follows Python practices."
                ],
                reason="The policy assertion is unsupported.",
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "Python exception handling uses try and except clauses." in result.answer
    assert "do not establish our company's internal policy" in result.answer
    assert "likely follows" not in result.answer
    assert "[S1]" not in result.answer
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert llm.draft_call_count == 3
    assert llm.evaluation_call_count == 2


def test_generator_does_not_ignore_unsupported_claims_when_evaluator_flags_pass():
    initial = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "Our company's internal error-handling policy likely follows the "
            "standard Python approach [S1]."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    revised = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [initial, revised],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
                unsupported_claims=[
                    "Our company's internal error-handling policy likely follows the standard Python approach."
                ],
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=False,
                citations_supported=True,
                code_examples_valid=True,
                reason="The answer does not explicitly limit the unsupported policy portion.",
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "try and except clauses" in result.answer
    assert "do not establish" in result.answer
    assert "likely follows" not in result.answer
    assert llm.evaluation_call_count == 3


def test_generator_repairs_missing_limitation_even_if_evaluator_flags_pass():
    initial = LLMAnswerDraft(
        answer="Python exception handling uses try and except clauses [S1].",
        citation_ids=["S1"],
        abstained=False,
    )
    revised = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM(
        [initial, revised],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
                reason=(
                    "The provided evidence does not establish company policy, "
                    "and the answer lacks this limitation."
                ),
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "try and except clauses" in result.answer
    assert "do not establish" in result.answer
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 2


def test_generator_evaluates_cited_partial_answer_from_abstaining_repair():
    initial = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "Our company's policy follows the standard Python approach [S1]."
        ),
        citation_ids=["S1"],
        abstained=False,
    )
    repaired = LLMAnswerDraft(
        answer=(
            "Python exception handling uses try and except clauses [S1]. "
            "The supplied passages do not establish our company's internal policy."
        ),
        citation_ids=["S1"],
        abstained=True,
        abstention_reason="The company policy is not documented.",
    )
    llm = FakeLLM(
        [initial, repaired],
        quality_evaluation=[
            AnswerQualityEvaluation(
                evidence_sufficient=False,
                citations_supported=False,
                code_examples_valid=True,
                unsupported_claims=["Our company's policy follows the standard Python approach."],
                reason="The policy claim is not supported.",
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=False,
                citations_supported=True,
                code_examples_valid=True,
                reason=(
                    "The provided evidence does not establish company policy, "
                    "and the answer lacks this limitation."
                ),
            ),
            AnswerQualityEvaluation(
                evidence_sufficient=True,
                citations_supported=True,
                code_examples_valid=True,
            ),
        ],
    )

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert "try and except clauses" in result.answer
    assert "do not establish" in result.answer
    assert result.abstention_reason is None
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 3


def test_uncited_evidence_limitation_is_not_a_factual_claim():
    evaluation = AnswerQualityEvaluation(
        evidence_sufficient=False,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=[
            "The company's internal error-handling policy is not covered by the provided evidence."
        ],
        reason="The provided evidence does not mention the company's internal policy.",
    )
    generator = AnswerGenerator(
        FakeLLM(LLMAnswerDraft(answer="unused", abstained=False), evaluation)
    )

    result = generator._evaluate_candidate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        (
            "Python exception handling uses try and except clauses [S1]. "
            "The company's internal error-handling policy is not covered by the provided evidence."
        ),
        ["S1"],
        [make_chunk()],
    )

    assert result.evidence_sufficient is True
    assert result.citations_supported is True
    assert result.unsupported_claims == []
    assert result.reason is None


def test_cited_evidence_limitation_is_not_accepted_as_a_fact():
    evaluation = AnswerQualityEvaluation(
        evidence_sufficient=False,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=[
            "The company's internal error-handling policy is not covered by the provided evidence."
        ],
        reason="The cited source does not establish this policy limitation.",
    )
    generator = AnswerGenerator(
        FakeLLM(LLMAnswerDraft(answer="unused", abstained=False), evaluation)
    )

    result = generator._evaluate_candidate(
        "Explain our company's internal error-handling policy.",
        "The company's internal error-handling policy is not covered by the provided evidence [S1].",
        ["S1"],
        [make_chunk()],
    )

    assert result.citations_supported is False
    assert result.unsupported_claims


def test_generator_abstains_without_citations_when_model_abstains():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="The evidence does not answer this question.",
            citation_ids=["S1"],
            abstained=True,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("Unknown question", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.abstention_reason == "The retrieved evidence is insufficient."


def test_generator_handles_empty_answer_when_model_abstains():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="",
            citation_ids=[],
            abstained=True,
            abstention_reason="The evidence is unrelated.",
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate("Unrelated question", [make_chunk()])

    assert result.abstained is True
    assert result.citations == []
    assert result.abstention_reason == "The evidence is unrelated."


def test_generator_does_not_call_llm_without_retrieved_chunks():
    llm = FakeLLM(LLMAnswerDraft(answer="This should not be called.", abstained=False))
    generator = AnswerGenerator(llm)

    result = generator.generate("Unknown question", [])

    assert result.abstained is True
    assert result.citations == []
    assert result.abstention_reason == "No evidence was retrieved."
    assert llm.call_count == 0


def test_generator_raises_controlled_error_for_malformed_model_answer():
    llm = FakeLLM(LLMAnswerDraft(answer="", citation_ids=["S1"], abstained=False))
    generator = AnswerGenerator(llm)

    with pytest.raises(LLMError, match="empty answer"):
        generator.generate("What is the answer?", [make_chunk()])


def test_password_question_with_irrelevant_evidence_does_not_return_a_guess():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="The private database password is a guessed-value.",
            citation_ids=["S1"],
            abstained=True,
            abstention_reason="The retrieved evidence does not discuss passwords.",
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "What is the private database password used by the Python documentation team?",
        [make_chunk()],
    )

    assert result.abstained is True
    assert result.citations == []
    assert "guessed-value" not in result.answer
    assert result.abstention_reason == ("The retrieved evidence does not discuss passwords.")


def test_generator_returns_supported_part_of_a_partially_relevant_answer():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer=(
                "Python exception handling uses try and except clauses [S1]. "
                "The supplied passages do not establish the company's "
                "internal error-handling policy."
            ),
            citation_ids=["S1"],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [make_chunk()],
    )

    assert result.abstained is False
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert "try and except" in result.answer
    assert "do not establish" in result.answer
    assert result.abstention_reason is None
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.evidence_sufficient is True
    assert result.quality_evaluation.citations_supported is True


def test_generator_abstains_for_irrelevant_evidence():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="The evidence does not cover Kubernetes cluster autoscaling.",
            citation_ids=[],
            abstained=True,
            abstention_reason="The retrieved evidence is unrelated to Kubernetes.",
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "What are the best practices for Kubernetes cluster autoscaling?",
        [make_chunk()],
    )

    assert result.abstained is True
    assert result.citations == []
    assert result.abstention_reason == "The retrieved evidence is unrelated to Kubernetes."


def test_generator_rejects_answer_without_citations():
    llm = FakeLLM(
        LLMAnswerDraft(
            answer="Python handles exceptions using try and except.",
            citation_ids=[],
            abstained=False,
        )
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "How does Python handle exceptions?",
        [make_chunk()],
    )

    assert result.abstained is True
    assert result.citations == []
    assert result.invalid_citations == []
    assert result.abstention_reason == (
        "The generated response did not include supporting citations."
    )


def test_generator_retries_to_add_missing_citations():
    uncited = LLMAnswerDraft(
        answer="Python uses try and except clauses to handle exceptions.",
        citation_ids=[],
        abstained=False,
    )
    cited = LLMAnswerDraft(
        answer="Python uses try and except clauses to handle exceptions [S1].",
        citation_ids=["S1"],
        abstained=False,
    )
    llm = FakeLLM([uncited, cited])
    generator = AnswerGenerator(llm)

    result = generator.generate("How do I handle exceptions?", [make_chunk()])

    assert result.abstained is False
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 1


def test_generator_recovers_when_second_attempt_answers_with_citation():
    llm = FakeLLM(
        [
            LLMAnswerDraft(
                answer="The evidence is insufficient.",
                citation_ids=[],
                abstained=True,
                abstention_reason="Initial attempt was uncertain.",
            ),
            LLMAnswerDraft(
                answer="Use try and except to handle exceptions [S1].",
                citation_ids=["S1"],
                abstained=False,
            ),
        ]
    )
    generator = AnswerGenerator(llm)

    result = generator.generate(
        "How do I handle exceptions?",
        [make_chunk()],
    )

    assert result.abstained is False
    assert result.citations == ["https://docs.python.org/3/tutorial/errors.html"]
    assert llm.draft_call_count == 2
    assert llm.evaluation_call_count == 1
