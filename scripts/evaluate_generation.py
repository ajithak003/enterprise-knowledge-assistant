"""Evaluate generated answers against a five-question quality set."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder
from knowledge_assistant.generation.generator import AnswerGenerator
from knowledge_assistant.generation.llm_client import OllamaLLMClient
from knowledge_assistant.reranking.cross_encoder_reranker import CrossEncoderReranker
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever

GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden" / "generation_v1.json"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "generation_quality_v1.json"


def _score_case(expected_behavior: str, result) -> tuple[bool, bool]:
    expected_abstention = expected_behavior == "abstain"
    abstention_correct = result.abstained == expected_abstention

    if expected_abstention:
        return abstention_correct, abstention_correct and not result.citations

    quality = result.quality_evaluation
    quality_passed = (
        not result.abstained
        and bool(result.citations)
        and quality is not None
        and quality.evidence_sufficient
        and quality.citations_supported
        and quality.code_examples_valid
        and not quality.unsupported_claims
    )
    return abstention_correct, quality_passed


def main() -> None:
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        golden = json.load(file)

    client = QdrantClient(url=settings.qdrant_url)
    retriever = None

    try:
        encoder = EmbeddingEncoder(
            model_name=settings.embedding_model,
            expected_dimension=settings.embedding_dimension,
        )
        retriever = HybridRetriever(
            encoder=encoder,
            client=client,
            collection_name=settings.qdrant_collection,
            top_k=5,
            candidate_k=20,
            rrf_k0=60,
        )
        reranker = CrossEncoderReranker()
        generator = AnswerGenerator(
            OllamaLLMClient(
                model_name="qwen2.5:3b",
                timeout_seconds=90.0,
            )
        )

        per_case = []
        for case in golden["cases"]:
            case_started = perf_counter()
            question = case["question"]
            candidates = retriever.retrieve_candidates(question)
            selected_chunks = reranker.rerank(
                query=question,
                candidates=candidates,
                top_k=5,
            )
            generation_started = perf_counter()
            result = generator.generate(question, selected_chunks)
            generation_latency_seconds = perf_counter() - generation_started
            case_latency_seconds = perf_counter() - case_started
            abstention_correct, quality_passed = _score_case(
                case["expected_behavior"],
                result,
            )

            quality = (
                result.quality_evaluation.model_dump()
                if result.quality_evaluation is not None
                else None
            )
            case_result = {
                "case_id": case["case_id"],
                "question": question,
                "expected_behavior": case["expected_behavior"],
                "abstained": result.abstained,
                "abstention_correct": abstention_correct,
                "answer_quality_passed": quality_passed,
                "answer": result.answer,
                "citations": result.citations,
                "invalid_citations": result.invalid_citations,
                "abstention_reason": result.abstention_reason,
                "quality_evaluation": quality,
                "unsupported_claims": (
                    quality["unsupported_claims"] if quality is not None else []
                ),
                "retrieved_chunk_ids": [chunk.chunk_id for chunk in selected_chunks],
                "generation_latency_seconds": round(generation_latency_seconds, 3),
                "case_latency_seconds": round(case_latency_seconds, 3),
            }
            per_case.append(case_result)
            print(
                f"{case['case_id']}: expected={case['expected_behavior']}, "
                f"abstained={result.abstained}, "
                f"quality_passed={quality_passed}"
            )
            print("  Answer:", result.answer)
            print("  Citations:", result.citations)
            print("  Quality:", quality)
            print(
                "  Latency:",
                f"generation={generation_latency_seconds:.2f}s, "
                f"retrieval+rerank+generation={case_latency_seconds:.2f}s",
            )

    finally:
        if retriever is not None:
            retriever.close()
        client.close()

    evaluated = [
        item["quality_evaluation"] for item in per_case if item["quality_evaluation"] is not None
    ]
    case_count = len(per_case)
    evaluated_count = len(evaluated)
    answered = [
        item
        for item in per_case
        if not item["abstained"] and item["quality_evaluation"] is not None
    ]
    generation_latencies = [item["generation_latency_seconds"] for item in per_case]
    case_latencies = [item["case_latency_seconds"] for item in per_case]
    report = {
        "dataset_version": golden["version"],
        "evaluated_at": datetime.now(UTC).isoformat(),
        "model": "qwen2.5:3b",
        "case_count": case_count,
        "metrics": {
            "abstention_accuracy": (
                sum(item["abstention_correct"] for item in per_case) / case_count
                if case_count
                else 0.0
            ),
            "answer_quality_pass_rate": (
                sum(item["answer_quality_passed"] for item in per_case) / case_count
                if case_count
                else 0.0
            ),
            "evidence_sufficiency_rate": (
                sum(item["evidence_sufficient"] for item in evaluated) / evaluated_count
                if evaluated_count
                else None
            ),
            "citation_support_rate": (
                sum(item["citations_supported"] for item in evaluated) / evaluated_count
                if evaluated_count
                else None
            ),
            "citation_precision": (
                sum(item["quality_evaluation"]["citations_supported"] for item in answered)
                / len(answered)
                if answered
                else None
            ),
            "code_validity_rate": (
                sum(item["code_examples_valid"] for item in evaluated) / evaluated_count
                if evaluated_count
                else None
            ),
            "unsupported_claim_count": sum(len(item["unsupported_claims"]) for item in evaluated),
            "evaluated_answer_count": evaluated_count,
            "generation_latency_seconds_mean": (
                sum(generation_latencies) / len(generation_latencies)
                if generation_latencies
                else 0.0
            ),
            "generation_latency_seconds_median": (
                median(generation_latencies) if generation_latencies else 0.0
            ),
            "case_latency_seconds_mean": (
                sum(case_latencies) / len(case_latencies) if case_latencies else 0.0
            ),
            "case_latency_seconds_median": median(case_latencies) if case_latencies else 0.0,
        },
        "results": per_case,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\nAggregate metrics:")
    print(json.dumps(report["metrics"], indent=2))
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
