import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

PROJECT_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(PROJECT_SRC))

# The patch bundle is intentionally limited to generation files. When these
# tests are run from the bundle alone, provide minimal test doubles for the
# three existing application modules that are expected to remain in the repo.
def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def ensure_package(name):
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package


def install_missing_application_stubs():
    if not has_module("knowledge_assistant.generation.llm_client"):
        module = ModuleType("knowledge_assistant.generation.llm_client")
        class LLMError(RuntimeError):
            pass
        class LLMClient:
            def generate_structured(self, *, prompt, system, response_model):
                raise NotImplementedError
        module.LLMError = LLMError
        module.LLMClient = LLMClient
        sys.modules[module.__name__] = module

    if not has_module("knowledge_assistant.retrieval.retriever"):
        ensure_package("knowledge_assistant.retrieval")
        module = ModuleType("knowledge_assistant.retrieval.retriever")
        class RetrievedChunk:
            pass
        module.RetrievedChunk = RetrievedChunk
        sys.modules[module.__name__] = module

    if not has_module("knowledge_assistant.citations.validator"):
        ensure_package("knowledge_assistant.citations")
        module = ModuleType("knowledge_assistant.citations.validator")
        module.CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
        sys.modules[module.__name__] = module

install_missing_application_stubs()

from knowledge_assistant.generation.evaluator import (
    AnswerQualityEvaluation,
    python_code_examples_are_valid,
)
from knowledge_assistant.generation.generator import AnswerGenerator
from knowledge_assistant.generation.llm_response import LLMAnswerDraft
from knowledge_assistant.generation.prompt import build_prompt


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def generate_structured(self, *, prompt, system, response_model):
        assert self.responses, f"No fake response left for {response_model.__name__}"
        value = self.responses.pop(0)
        assert isinstance(value, response_model), (type(value), response_model)
        return value


def chunk(text="A try statement may have more than one except clause.", url="https://example.com/errors"):
    return SimpleNamespace(title="Python errors", source_url=url, text=text)


def good_evaluation():
    return AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=True,
        code_examples_valid=True,
        unsupported_claims=[],
        reason=None,
    )


def test_prompt_preserves_all_evidence_and_requires_full_passage_review():
    chunks = [chunk("The first passage."), chunk("Multiple except clauses are supported.", "https://example.com/other")]
    prompt, source_map = build_prompt("How do except clauses work?", chunks)
    assert "The first passage." in prompt
    assert "Multiple except clauses are supported." in prompt
    assert "inspect all passages" in prompt.lower()
    assert "claim-specific" in prompt.lower()
    assert "do not add citations to evidence limitations" in prompt.lower()
    assert source_map == {"S1": "https://example.com/errors", "S2": "https://example.com/other"}


def test_python_code_validator_accepts_valid_code():
    assert python_code_examples_are_valid("```python\ntry:\n    run()\nexcept ValueError:\n    recover()\n```")


def test_python_code_validator_rejects_invalid_syntax():
    assert not python_code_examples_are_valid("```python\nexceptRuntimeError, TypeError:\n    recover()\n```")


def test_python_code_validator_rejects_unclosed_python_fence():
    assert not python_code_examples_are_valid("```python\nprint('hello')")


def test_irrelevant_question_remains_abstained():
    llm = FakeLLM([
        LLMAnswerDraft(answer="", citation_ids=[], abstained=True, abstention_reason="No relevant evidence."),
        LLMAnswerDraft(answer="No useful part is supported.", citation_ids=[], abstained=True, abstention_reason="No relevant evidence."),
    ])
    result = AnswerGenerator(llm).generate("How do I play cricket in rain?", [chunk()])
    assert result.abstained is True
    assert result.citations == []


def test_supported_multiple_except_question_is_not_abstained():
    answer = "A try statement may have more than one except clause, with handlers for different exceptions. [S1]"
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])
    result = AnswerGenerator(llm).generate("How do multiple except clauses work?", [chunk()])
    assert result.abstained is False
    assert result.answer == (
        "A try statement may have more than one except clause, "
        "with handlers for different exceptions."
    )
    assert result.citations == ["https://example.com/errors"]
    assert result.quality_evaluation is not None


def test_covered_question_recovers_from_false_abstention():
    answer = "A try statement may have more than one except clause, with handlers for different exceptions."
    llm = FakeLLM([
        LLMAnswerDraft(
            answer="The supplied passages do not cover multiple except clauses.",
            citation_ids=[],
            abstained=True,
            abstention_reason="No relevant evidence.",
        ),
        LLMAnswerDraft(answer=f"{answer} [S1]", citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])
    result = AnswerGenerator(llm).generate(
        "How do multiple except clauses work?",
        [chunk()],
    )
    assert result.abstained is False
    assert "do not cover" not in result.answer
    assert result.answer == answer
    assert result.citations == ["https://example.com/errors"]


def test_unsupported_claim_that_topic_is_absent_is_removed_when_passage_covers_it():
    answer = (
        "The supplied passages do not cover multiple except clauses. [S1] "
        "A try statement may have more than one except clause. [S1]"
    )
    unsupported = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["The supplied passages do not cover multiple except clauses."],
        reason="The passage explicitly describes multiple except clauses.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        unsupported,
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "How do multiple except clauses work?",
        [chunk()],
    )

    assert result.abstained is False
    assert "do not cover" not in result.answer
    assert "more than one except clause" in result.answer
    assert "[S1]" not in result.answer


def test_partial_company_policy_answer_removes_unsupported_policy_claim():
    answer = (
        "Python uses try and except clauses to handle exceptions [S1]. "
        "Our company policy probably follows standard Python practices [S1]. "
        "The supplied passages do not establish our company's internal policy [S1]."
    )
    unsupported = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["Our company policy probably follows standard Python practices."],
        reason="The supplied passage does not establish company policy.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        unsupported,
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal error-handling policy.",
        [chunk()],
    )

    assert result.abstained is False
    assert "Python uses try and except clauses" in result.answer
    assert "do not establish our company's internal policy" in result.answer
    assert "probably follows" not in result.answer
    assert "[S1]" not in result.answer
    assert result.citations == ["https://example.com/errors"]


def test_evaluator_claim_not_present_in_answer_does_not_force_abstention():
    answer = (
        "Python uses try and except clauses to handle exceptions [S1]. "
        "The supplied passages do not establish company policy [S1]."
    )
    evaluation = good_evaluation().model_copy(
        update={
            "unsupported_claims": [
                "The moon is made of cheese.",
            ]
        }
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        evaluation,
    ])

    result = AnswerGenerator(llm).generate(
        "Explain Python exception handling and our company's internal policy.",
        [chunk()],
    )

    assert result.abstained is False
    assert result.answer == (
        "Python uses try and except clauses to handle exceptions. "
        "The supplied passages do not establish company policy."
    )
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.unsupported_claims == []


def test_unsupported_claim_conflicts_with_passing_flags_and_triggers_repair():
    answer = "Use try and except clauses to handle exceptions [S1]."
    repaired_answer = "Use try and except clauses to handle exceptions [S1]."
    inconsistent_evaluation = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=True,
        code_examples_valid=True,
        unsupported_claims=["Use try and except clauses to handle exceptions."],
        reason="This claim is unsupported by the evidence.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        inconsistent_evaluation,
        LLMAnswerDraft(answer=repaired_answer, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "How do I handle exceptions?",
        [chunk()],
    )

    assert result.abstained is False
    assert result.answer == "Use try and except clauses to handle exceptions."
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.unsupported_claims == []
    assert result.quality_evaluation.reason is None
    assert not llm.responses


def test_structured_and_inline_citations_must_match_and_are_retried():
    answer = "A try statement may have more than one except clause. [S1]"
    llm = FakeLLM([
        LLMAnswerDraft(answer=answer, citation_ids=["S2"], abstained=False),
        LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])
    result = AnswerGenerator(llm).generate("How do multiple except clauses work?", [chunk()])
    assert result.abstained is False
    assert result.answer == "A try statement may have more than one except clause."


def test_valid_label_for_unrelated_chunk_is_rejected_then_repaired():
    unrelated_claim = "The Kubernetes cluster scales automatically. [S1]"
    repaired = "Kubernetes autoscaling is described in the supplied passage. [S2]"
    unsupported = AnswerQualityEvaluation(
        evidence_sufficient=False,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["The Kubernetes cluster scales automatically."],
        reason="S1 discusses Python exceptions and does not support this claim.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=unrelated_claim, citation_ids=["S1"], abstained=False),
        unsupported,
        LLMAnswerDraft(answer=repaired, citation_ids=["S2"], abstained=False),
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "How does Kubernetes autoscaling work?",
        [
            chunk("Python try statements can contain except clauses."),
            chunk("Kubernetes autoscaling adjusts capacity based on demand.", "https://example.com/k8s"),
        ],
    )

    assert result.abstained is False
    assert result.answer == "Kubernetes autoscaling is described in the supplied passage."
    assert result.citations == ["https://example.com/k8s"]


def test_multiple_claims_in_sentence_are_repaired_with_separate_citations():
    combined_claim = "Python uses try and except clauses, and Kubernetes scales based on demand. [S1]"
    repaired = (
        "Python uses try and except clauses [S1]. "
        "Kubernetes scales based on demand [S2]."
    )
    unsupported = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["Kubernetes scales based on demand."],
        reason="S1 only supports the Python claim; S2 supports the Kubernetes claim.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=combined_claim, citation_ids=["S1"], abstained=False),
        unsupported,
        LLMAnswerDraft(answer=repaired, citation_ids=["S1", "S2"], abstained=False),
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "Explain Python exceptions and Kubernetes scaling.",
        [
            chunk("Use try and except to handle Python exceptions."),
            chunk("Kubernetes scales based on demand.", "https://example.com/k8s"),
        ],
    )

    assert result.abstained is False
    assert result.answer == (
        "Python uses try and except clauses. Kubernetes scales based on demand."
    )
    assert result.citations == [
        "https://example.com/errors",
        "https://example.com/k8s",
    ]


def test_cited_limitation_is_revised_to_uncited_limitation():
    incorrect = (
        "Python uses try and except clauses [S1]. "
        "The supplied passages do not establish our internal policy [S1]."
    )
    repaired = (
        "Python uses try and except clauses [S1]. "
        "The supplied passages do not establish our internal policy."
    )
    cited_limitation = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=[],
        reason="The policy limitation is not a fact asserted by S1 and should not cite it.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=incorrect, citation_ids=["S1"], abstained=False),
        cited_limitation,
        LLMAnswerDraft(answer=repaired, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])

    result = AnswerGenerator(llm).generate(
        "Explain Python exceptions and our internal policy.",
        [chunk()],
    )

    assert result.abstained is False
    assert result.answer == (
        "Python uses try and except clauses. "
        "The supplied passages do not establish our internal policy."
    )
    assert result.citations == ["https://example.com/errors"]


def test_unsupported_answer_is_revised_and_re_evaluated():
    bad = "If no handler matches, Python always raises TypeError. [S1]"
    revised = "A try statement may have more than one except clause. [S1]"
    failed_evaluation = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["Python always raises TypeError"],
        reason="The source does not support the TypeError claim.",
    )
    llm = FakeLLM([
        LLMAnswerDraft(answer=bad, citation_ids=["S1"], abstained=False),
        failed_evaluation,
        LLMAnswerDraft(answer=revised, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])
    result = AnswerGenerator(llm).generate("How do multiple except clauses work?", [chunk()])
    assert result.abstained is False
    assert result.answer == "A try statement may have more than one except clause."


def test_exhausted_quality_repair_retries_abstain_after_final_evaluation():
    answer = (
        "Python handles exceptions with try and except [S1]. "
        "Python always raises TypeError when no handler matches [S1]."
    )
    invalid_evaluation = AnswerQualityEvaluation(
        evidence_sufficient=True,
        citations_supported=False,
        code_examples_valid=True,
        unsupported_claims=["Python always raises TypeError when no handler matches."],
        reason="The evidence does not support the TypeError claim.",
    )
    class AlwaysFailingQualityLLM:
        def __init__(self):
            self.draft_calls = 0
            self.evaluation_calls = 0

        def generate_structured(self, *, prompt, system, response_model):
            if response_model is AnswerQualityEvaluation:
                self.evaluation_calls += 1
                return invalid_evaluation
            self.draft_calls += 1
            return LLMAnswerDraft(answer=answer, citation_ids=["S1"], abstained=False)

    llm = AlwaysFailingQualityLLM()

    result = AnswerGenerator(llm).generate(
        "How are exceptions handled?",
        [chunk()],
    )

    assert result.abstained is True
    assert result.citations == []
    assert result.quality_evaluation is not None
    assert result.quality_evaluation.citations_supported is False
    assert llm.draft_calls > 1
    assert llm.evaluation_calls > 1


def test_invalid_code_is_revised_even_if_llm_evaluator_approves_it():
    bad = "Example: ```python\nexceptRuntimeError, TypeError:\n    recover()\n``` [S1]"
    revised = "The supplied passage describes multiple except clauses. [S1]"
    llm = FakeLLM([
        LLMAnswerDraft(answer=bad, citation_ids=["S1"], abstained=False),
        good_evaluation(),  # deterministic validation overrides this code verdict
        LLMAnswerDraft(answer=revised, citation_ids=["S1"], abstained=False),
        good_evaluation(),
    ])
    result = AnswerGenerator(llm).generate("Show me how multiple except clauses work.", [chunk()])
    assert result.abstained is False
    assert result.answer == "The supplied passage describes multiple except clauses."
