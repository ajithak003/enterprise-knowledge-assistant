import re

from knowledge_assistant.citations.validator import CITATION_PATTERN
from knowledge_assistant.generation.evaluator import (
    MALFORMED_INLINE_EXCEPT_PATTERN,
    PYTHON_FENCE_OPEN_PATTERN,
    AnswerEvaluator,
    AnswerQualityEvaluation,
    python_code_examples_are_valid,
)
from knowledge_assistant.generation.llm_client import LLMClient, LLMError
from knowledge_assistant.generation.llm_response import LLMAnswerDraft
from knowledge_assistant.generation.prompt import SYSTEM_PROMPT, build_prompt
from knowledge_assistant.generation.response import AnswerResponse
from knowledge_assistant.retrieval.retriever import RetrievedChunk

INLINE_CITATION_TAG_PATTERN = re.compile(r"\[S\d+(?:\s*,\s*S\d+)*\]")
MALFORMED_CITATION_GROUP_PATTERN = re.compile(r"\[S\d+(?:\s*,\s*S\d+)+\]")


class AnswerGenerator:
    """Generate grounded answers and fail closed after bounded quality retries."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.evaluator = AnswerEvaluator(llm)

    def _generate_draft(self, prompt: str) -> LLMAnswerDraft:
        draft = self.llm.generate_structured(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            response_model=LLMAnswerDraft,
        )
        if not isinstance(draft, LLMAnswerDraft):
            raise LLMError("The LLM returned an invalid structured response.")
        return draft

    @staticmethod
    def _inline_citation_ids(answer: str) -> list[str]:
        return list(dict.fromkeys(CITATION_PATTERN.findall(answer)))

    @staticmethod
    def _strip_inline_citation_markers(answer: str) -> str:
        answer = INLINE_CITATION_TAG_PATTERN.sub("", answer)
        answer = re.sub(r"[ \t]+([.,;:!?])", r"\1", answer)
        answer = re.sub(r"[:;]\s*\.", ".", answer)
        answer = re.sub(r"(?<!\.)\.(?:\s*\.)+(?!\.)", ".", answer)
        return re.sub(r"[ \t]{2,}", " ", answer).strip()

    @classmethod
    def _citation_ids(cls, draft: LLMAnswerDraft) -> list[str]:
        """Return inline labels; structured IDs are checked separately for consistency."""
        return cls._inline_citation_ids(draft.answer)

    @classmethod
    def _repair_missing_inline_citations(cls, draft: LLMAnswerDraft) -> LLMAnswerDraft:
        """Recover when the model returns source IDs but omits inline markers.

        The IDs are still validated against the retrieved source map, and the
        quality evaluator still checks whether those sources support the answer.
        This is a format repair, not proof that the citations are valid.
        """
        if cls._inline_citation_ids(draft.answer) or not draft.citation_ids:
            return draft
        valid_format_ids = list(
            dict.fromkeys(
                citation_id.strip()
                for citation_id in draft.citation_ids
                if re.fullmatch(r"S\d+", citation_id.strip())
            )
        )
        if not valid_format_ids:
            return draft
        markers = " ".join(f"[{citation_id}]" for citation_id in valid_format_ids)
        answer = draft.answer.rstrip()
        if not answer:
            return draft
        return draft.model_copy(update={"answer": f"{answer} {markers}"})

    @staticmethod
    def _citations_are_consistent(draft: LLMAnswerDraft) -> bool:
        """Check inline citation syntax; validate IDs against source_map separately.

        The inline markers are authoritative because they are attached to claims.
        ``citation_ids`` is a redundant model-generated field and can disagree
        even when the answer's inline citations are valid. The downstream
        citation validator derives IDs from the answer and checks them against
        the retrieved source map, so this method must not reject on field mismatch.
        """
        if MALFORMED_CITATION_GROUP_PATTERN.search(draft.answer):
            return False
        inline_ids = list(dict.fromkeys(CITATION_PATTERN.findall(draft.answer)))
        return bool(inline_ids)

    @staticmethod
    def _unknown_citations(citation_ids: list[str], source_map: dict[str, str]) -> set[str]:
        return set(citation_ids) - set(source_map)

    @staticmethod
    def _invalid_citation_response(
        invalid_ids: set[str] | None = None,
        reason: str = "The generated response contained invalid citations.",
    ) -> AnswerResponse:
        return AnswerResponse(
            answer="I couldn't validate the citations for this answer.",
            citations=[],
            abstained=True,
            abstention_reason=reason,
            invalid_citations=sorted(invalid_ids or set()),
        )

    @staticmethod
    def _abstention_response(
        reason: str | None,
        quality_evaluation: AnswerQualityEvaluation | None = None,
    ) -> AnswerResponse:
        return AnswerResponse(
            answer="I couldn't find sufficient supporting documentation to answer this question.",
            citations=[],
            abstained=True,
            abstention_reason=reason or "The retrieved evidence is insufficient.",
            invalid_citations=[],
            quality_evaluation=quality_evaluation,
        )

    def _retry_after_abstention(
        self,
        prompt: str,
        allowed_source_ids: list[str],
    ) -> LLMAnswerDraft:
        retry_prompt = (
            f"{prompt}\n\nReconsider the question by inspecting every supplied passage. "
            "If any useful part is supported, answer that part and set abstained=false, "
            "even if another part is unsupported. Put each exact source label literally "
            "in the answer string immediately after the claim it supports, and include "
            "the same label without brackets in citation_ids. Do not cite evidence "
            "limitations. Set abstained=true only if no useful part is supported; then "
            "return a brief reason and no citation IDs. Do not invent facts or labels.\n"
            "Response format example only: "
            '{"answer":"A supported claim [S1].","citation_ids":["S1"],'
            '"abstained":false,"abstention_reason":null}\n'
            f"Allowed citation IDs: {allowed_source_ids}."
        )
        return self._generate_draft(retry_prompt)

    def _retry_with_citations(
        self,
        prompt: str,
        allowed_source_ids: list[str],
    ) -> LLMAnswerDraft:
        retry_prompt = (
            f"{prompt}\n\n"
            "Answer again using only the supplied passages. If any part is supported, "
            "set abstained=false even if another part cannot be answered. Set "
            "abstained=true only if no useful part is supported. For an explanation, "
            "use two to four concise prose sentences when evidence supports it; "
            "cover the approach, main behavior or steps, and a relevant detail. "
            "Do not reduce a supported explanation to a generic one-line summary. "
            "Do not write code unless the "
            "question explicitly asks for it. Put an exact source marker such as [S1] literally inside the "
            "answer string immediately after the claim it supports. Put the same "
            "label without brackets in citation_ids. The structured IDs alone do "
            "not count as inline citations. Choose the most relevant allowed source "
            "that actually supports each claim; do not list all sources. Leave "
            "evidence limitations uncited.\n"
            "Required response shape example:\n"
            '{"answer":"Use try and except clauses to handle exceptions [S1].",'
            '"citation_ids":["S1"],"abstained":false,'
            '"abstention_reason":null}\n'
            "The example only demonstrates format. Do not repeat its claim unless "
            "your evidence supports it. Now answer the question using the exact shape.\n"
            f"Allowed citation IDs: {allowed_source_ids}."
        )
        return self._generate_draft(retry_prompt)

    def _retry_structured_citation_ids(
        self,
        prompt: str,
        draft: LLMAnswerDraft,
        inline_ids: list[str],
    ) -> LLMAnswerDraft:
        retry_prompt = (
            f"{prompt}\n\nThe candidate answer already contains inline citation "
            f"labels in this exact order: {inline_ids}.\n"
            "Return the candidate answer text unchanged, and set citation_ids to "
            "exactly the same labels in the same order, without brackets. Do not "
            "add, remove, or move inline citations. Do not change any claims. "
            "Return abstained=false.\n\n"
            f"Candidate answer to preserve exactly:\n{draft.answer}"
        )
        return self._generate_draft(retry_prompt)

    def _retry_after_quality_failure(
        self,
        prompt: str,
        allowed_source_ids: list[str],
        answer: str,
        reason: str,
        unsupported_claims: list[str],
    ) -> LLMAnswerDraft:
        unsupported_feedback = ""
        if unsupported_claims:
            claims = "\n".join(f"- {claim}" for claim in unsupported_claims)
            unsupported_feedback = (
                "\nClaims that must be removed, not repeated or hedged:\n" f"{claims}\n"
            )
        retry_prompt = (
            f"{prompt}\n\nRevise this candidate answer to fix the quality issues. "
            "Inspect all passages. For an explanation, give two to four concise "
            "sentences when the evidence supports it; cover the core approach and "
            "relevant details rather than a generic one-line summary. Otherwise use "
            "the length the question needs. Keep "
            "supported claims even when another question part is unsupported. State "
            "the subject of each supported answer directly, answer each supported "
            "part of the question, and state unsupported parts as limitations without "
            "guessing. Put an exact inline source label immediately after each "
            "supported claim, and include exactly those labels without brackets in "
            "citation_ids. The citation_ids field alone is not a citation. Choose "
            "the most specific source per claim; do not cite every "
            "available source or cite a limitation. Do not include code unless the question "
            "explicitly asks for code and the evidence supports a complete valid example.\n\n"
            f"Candidate answer:\n{answer}\n\nQuality feedback:\n{reason}"
            f"{unsupported_feedback}\n"
            "Remove an unsupported claim only if the candidate actually asserts it. "
            "Do not interpret a question part or a supported paraphrase as an "
            "unsupported claim.\n"
            f"Allowed citation IDs: {allowed_source_ids}."
        )
        return self._generate_draft(retry_prompt)

    def _retry_quality_citations(
        self,
        prompt: str,
        allowed_source_ids: list[str],
        draft: LLMAnswerDraft,
        unsupported_claims: list[str],
    ) -> LLMAnswerDraft:
        unsupported_feedback = ""
        if unsupported_claims:
            claims = "\n".join(f"- {claim}" for claim in unsupported_claims)
            unsupported_feedback = (
                "\nDo not repeat or hedge these unsupported claims:\n" f"{claims}\n"
            )
        retry_prompt = (
            f"{prompt}\n\nRepair this candidate answer after quality review. "
            "Make only the changes needed to keep supported content, remove "
            "unsupported assertions instead of paraphrasing them, and explicitly "
            "limit requested details that the passages do not establish. Use at "
            "most two concise sentences: one supported explanation and, if needed, "
            "one evidence limitation. Do not add examples, code, or extra claims. "
            "Put exact inline source labels immediately after each factual claim "
            "they support and repeat exactly those labels, in order, without brackets "
            "in citation_ids. Do not cite an evidence limitation. Set abstained=false "
            "if any useful supported part remains; otherwise set it true and return "
            "no citation IDs.\n"
            "Required response shape example:\n"
            '{"answer":"A supported explanation [S1]. The passages do not '
            'establish the requested detail.","citation_ids":["S1"],'
            '"abstained":false,"abstention_reason":null}\n'
            f"{unsupported_feedback}\nCandidate answer:\n{draft.answer}\n"
            f"Allowed citation IDs: {allowed_source_ids}."
        )
        return self._generate_draft(retry_prompt)

    def _evaluate_candidate(
        self,
        question: str,
        answer: str,
        citation_ids: list[str],
        chunks: list[RetrievedChunk],
    ) -> AnswerQualityEvaluation:
        """Evaluate claims and apply deterministic Python syntax checks.

        Do not use word-overlap heuristics to discard evaluator findings, and do
        not override evidence/citation verdicts based on keyword patterns.
        """
        evaluation = self.evaluator.evaluate(
            question=question,
            answer=answer,
            citation_ids=citation_ids,
            chunks=chunks,
        )
        contains_code = bool(
            PYTHON_FENCE_OPEN_PATTERN.search(answer)
            or MALFORMED_INLINE_EXCEPT_PATTERN.search(answer)
            or re.search(r"\btry\s*:", answer, re.IGNORECASE)
        )
        deterministic_code_valid = python_code_examples_are_valid(answer)
        code_valid = deterministic_code_valid and (
            evaluation.code_examples_valid or not contains_code
        )
        citations_supported = evaluation.citations_supported
        reason = evaluation.reason

        if evaluation.unsupported_claims:
            citations_supported = False
            if not reason:
                reason = "The evaluator identified unsupported factual claims."
        if not code_valid and not reason:
            reason = "The answer contains invalid or unsupported Python code."
        if (
            evaluation.evidence_sufficient
            and citations_supported
            and code_valid
            and not evaluation.unsupported_claims
        ):
            reason = None

        if (
            code_valid != evaluation.code_examples_valid
            or citations_supported != evaluation.citations_supported
            or reason != evaluation.reason
        ):
            evaluation = evaluation.model_copy(
                update={
                    "code_examples_valid": code_valid,
                    "citations_supported": citations_supported,
                    "reason": reason,
                }
            )
        return evaluation

    @classmethod
    def _quality_failure_reason(
        cls,
        evaluation: AnswerQualityEvaluation,
        answer: str,
    ) -> str | None:
        failures: list[str] = []
        if not evaluation.evidence_sufficient:
            failures.append(
                evaluation.reason or "The answer is not sufficiently supported by the evidence."
            )
        if not evaluation.citations_supported:
            failures.append(
                evaluation.reason or "One or more citations do not support their claims."
            )
        if not evaluation.code_examples_valid:
            failures.append(
                evaluation.reason or "The answer contains an invalid or unsupported code example."
            )
        if evaluation.unsupported_claims:
            failures.append(
                "Unsupported factual claims: " + "; ".join(evaluation.unsupported_claims)
            )
        return " ".join(dict.fromkeys(failures)) or None

    def _validate_draft_citations(
        self,
        draft: LLMAnswerDraft,
        source_map: dict[str, str],
    ) -> tuple[list[str] | None, AnswerResponse | None]:
        if not draft.citation_ids and not self._inline_citation_ids(draft.answer):
            return None, self._invalid_citation_response(
                reason="The generated response did not include supporting citations."
            )
        if not self._citations_are_consistent(draft):
            return None, self._invalid_citation_response(
                reason="Inline citations and structured citation_ids did not match."
            )
        citation_ids = self._citation_ids(draft)
        unknown_ids = self._unknown_citations(citation_ids, source_map)
        if unknown_ids:
            return None, self._invalid_citation_response(unknown_ids)
        return citation_ids, None

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")
        if not chunks:
            return self._abstention_response("No evidence was retrieved.")

        prompt, source_map = build_prompt(question, chunks)
        allowed_ids = list(source_map)
        draft = self._repair_missing_inline_citations(self._generate_draft(prompt))

        if draft.abstained or not draft.answer.strip():
            draft = self._repair_missing_inline_citations(
                self._retry_after_abstention(prompt, allowed_ids)
            )

        if (
            draft.abstained
            and not self._inline_citation_ids(draft.answer)
            and not draft.citation_ids
        ):
            return self._abstention_response(draft.abstention_reason)

        for _ in range(2):
            if not draft.answer.strip() or self._citations_are_consistent(draft):
                break
            inline_ids = self._inline_citation_ids(draft.answer)
            if inline_ids:
                draft = self._retry_structured_citation_ids(prompt, draft, inline_ids)
            else:
                draft = self._repair_missing_inline_citations(
                    self._retry_with_citations(prompt, allowed_ids)
                )

        if draft.abstained:
            return self._abstention_response(draft.abstention_reason)
        if not draft.answer.strip():
            raise LLMError("The model returned an empty answer after retry.")

        citation_ids, error_response = self._validate_draft_citations(draft, source_map)
        if error_response:
            return error_response
        assert citation_ids is not None

        answer = draft.answer.strip()
        evaluation = self._evaluate_candidate(question, answer, citation_ids, chunks)
        failure_reason = self._quality_failure_reason(evaluation, answer)

        for _ in range(5):
            if not failure_reason:
                break
            # Do not delete sentences using token-overlap matching: it can remove
            # supported paraphrases or retain unsupported claims. Ask the model to
            # revise, then validate citations and quality again.
            draft = self._repair_missing_inline_citations(
                self._retry_after_quality_failure(
                    prompt,
                    allowed_ids,
                    answer,
                    failure_reason,
                    evaluation.unsupported_claims,
                )
            )
            if not draft.answer.strip():
                return self._abstention_response(
                    draft.abstention_reason or "The revised answer was empty after quality review.",
                    evaluation,
                )
            if not self._citations_are_consistent(draft):
                for _ in range(2):
                    if not draft.answer.strip() or self._citations_are_consistent(draft):
                        break
                    inline_ids = self._inline_citation_ids(draft.answer)
                    if inline_ids:
                        draft = self._retry_structured_citation_ids(
                            prompt,
                            draft,
                            inline_ids,
                        )
                    else:
                        draft = self._retry_quality_citations(
                            prompt,
                            allowed_ids,
                            draft,
                            evaluation.unsupported_claims,
                        )
            if draft.abstained:
                return self._abstention_response(
                    draft.abstention_reason or failure_reason,
                    evaluation,
                )

            citation_ids, error_response = self._validate_draft_citations(draft, source_map)
            if error_response:
                return error_response
            assert citation_ids is not None

            answer = draft.answer.strip()
            evaluation = self._evaluate_candidate(question, answer, citation_ids, chunks)
            failure_reason = self._quality_failure_reason(evaluation, answer)

        if failure_reason:
            return self._abstention_response(
                evaluation.reason or failure_reason,
                evaluation,
            )

        citation_urls = list(dict.fromkeys(source_map[source_id] for source_id in citation_ids))
        return AnswerResponse(
            answer=self._strip_inline_citation_markers(answer),
            citations=citation_urls,
            abstained=False,
            abstention_reason=None,
            invalid_citations=[],
            quality_evaluation=evaluation,
        )
