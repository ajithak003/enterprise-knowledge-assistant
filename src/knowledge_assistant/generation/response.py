from pydantic import BaseModel, Field

from knowledge_assistant.generation.evaluator import AnswerQualityEvaluation


class AnswerResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    abstained: bool
    abstention_reason: str | None = None
    invalid_citations: list[str] = Field(default_factory=list)
    quality_evaluation: AnswerQualityEvaluation | None = None
