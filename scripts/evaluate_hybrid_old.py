                    f"combined_rrf_contribution={dense_score + bm25_score:.6f}"
                )

            fused = weighted_reciprocal_rank_fusion(
                [
                    [chunk.chunk_id for chunk in dense_results],
                    [doc.chunk_id for doc in bm25_results],
                ],
                weights=WEIGHTS,
                k0=RRF_K0,
                top_k=CANDIDATE_K,
            )

            candidates = []
            for result in fused:
                document = retriever.documents_by_id.get(result.chunk_id)
                if document is None:
                    continue
                candidates.append(
                    RetrievedChunk(
                        chunk_id=document.chunk_id,
                        text=document.text,
                        title=document.title,
                        source_url=document.source_url,
                        score=result.score,
                        document_id=document.document_id,
                        chunk_index=document.chunk_index,
                    )
                )

            # Baseline: top K from the fused list, before reranking.
            baseline = candidates[:K]

            # Reranker scores all candidates and returns its final top K.
            reranked = reranker.rerank(query, candidates, top_k=K)

            print(f"\nFUSED CANDIDATES: {len(candidates)}")
            for rank, chunk in enumerate(candidates, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"RRF={chunk.score:.6f}"
                )

            print("\nBASELINE HYBRID TOP 5")
            for rank, chunk in enumerate(baseline, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"RRF={chunk.score:.6f}"
                )

            print("\nRERANKED TOP 5")
            for rank, chunk in enumerate(reranked, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"cross_encoder_score={chunk.score:.6f}"
                )

            baseline_metrics = evaluate_ranked_list(baseline, relevant_ids)
            reranked_metrics = evaluate_ranked_list(reranked, relevant_ids)

            baseline_rankings.append(baseline_metrics["retrieved_chunk_ids"])
            reranked_rankings.append(reranked_metrics["retrieved_chunk_ids"])
            relevant_sets.append(relevant_ids)

            per_query_results.append(
                {
                    "query_id": item["query_id"],
                    "query": query,
                    "relevant_chunk_ids": sorted(relevant_ids),
                    "candidate_count": len(candidates),
                    "baseline_hybrid": baseline_metrics,
                    "hybrid_reranked": reranked_metrics,
                }
            )

            print("\nMETRIC COMPARISON")
            print(
                f"Precision@5: baseline={baseline_metrics['precision_at_5']:.3f}, "
                f"reranked={reranked_metrics['precision_at_5']:.3f}"
            )
            print(
                f"Recall@5:    baseline={baseline_metrics['recall_at_5']:.3f}, "
                f"reranked={reranked_metrics['recall_at_5']:.3f}"
            )
            print(
                f"RR:          baseline={baseline_metrics['reciprocal_rank']:.3f}, "
                f"reranked={reranked_metrics['reciprocal_rank']:.3f}"
            )

    finally:
        retriever.close()
        client.close()

    query_count = len(per_query_results)

    def mean_metric(pipeline: str, metric: str) -> float:
        if not query_count:
            return 0.0
        return sum(item[pipeline][metric] for item in per_query_results) / query_count

    report = {
        "dataset_version": golden["version"],
        "collection": settings.qdrant_collection,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "query_count": query_count,
        "k": K,
        "candidate_k": CANDIDATE_K,
        "rrf_k0": RRF_K0,
        "weights": list(WEIGHTS),
        "baseline": {
            "name": "hybrid_dense_bm25_weighted_rrf",
            "mean_precision_at_5": mean_metric("baseline_hybrid", "precision_at_5"),
            "mean_recall_at_5": mean_metric("baseline_hybrid", "recall_at_5"),
            "mean_reciprocal_rank": mean_reciprocal_rank(
                baseline_rankings, relevant_sets
            ),
        },
        "reranked": {
            "name": "hybrid_dense_bm25_weighted_rrf_cross_encoder",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "mean_precision_at_5": mean_metric("hybrid_reranked", "precision_at_5"),
            "mean_recall_at_5": mean_metric("hybrid_reranked", "recall_at_5"),
            "mean_reciprocal_rank": mean_reciprocal_rank(
                reranked_rankings, relevant_sets
            ),
        },
        "results": per_query_results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "hybrid_vs_reranked.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== OVERALL COMPARISON ===")
    print(json.dumps({key: report[key] for key in ("baseline", "reranked")}, indent=2))
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
