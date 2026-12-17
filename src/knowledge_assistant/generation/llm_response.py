from pydantic import BaseModel, Field


class LLMAnswerDraft(BaseModel):
    answer: str = Field(
        description=(
            "A concise answer grounded only in supplied passages. Put exact inline "
            "labels such as [S1] in the answer after supported claims; citation_ids "
            "does not replace inline labels. State unsupported parts as limitations."
        )
    )
    citation_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Exact source labels used inline next to the specific claims they support, "
            "without brackets. For a non-abstained answer, these must match the inline labels."
        ),
    )
    abstained: bool = Field(
        description=(
            "True only when no useful part of the question can be answered from "
            "the supplied evidence; false for any useful supported partial answer."
        )
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Evidence-based reason for abstaining; null when abstained is false.",
    )
