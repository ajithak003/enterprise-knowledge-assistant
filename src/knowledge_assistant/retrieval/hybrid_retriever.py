"""Combine dense semantic retrieval and BM25 using RRF."""

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder
from knowledge_assistant.retrieval.bm25_retriever import BM25Retriever
from knowledge_assistant.retrieval.corpus_loader import load_corpus
from knowledge_assistant.retrieval.retriever import (
    RetrievedChunk,
    SemanticRetriever,
)
from knowledge_assistant.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Retrieve candidates through dense and lexical search, then fuse rankings."""

    def __init__(
        self,
        encoder: EmbeddingEncoder,
        client: QdrantClient,
        collection_name: str = settings.qdrant_collection,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k0: int = 60,
    ):
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be greater than zero")
        if rrf_k0 <= 0:
            raise ValueError("rrf_k0 must be greater than zero")

        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k0 = rrf_k0

        corpus = load_corpus(client, collection_name)
        self.bm25 = BM25Retriever(corpus)
        self.documents_by_id = {document.chunk_id: document for document in corpus}

        self.semantic = SemanticRetriever(
            encoder=encoder,
            qdrant_client=client,
            collection_name=collection_name,
            top_k=candidate_k,
        )

    def retrieve_candidates(self, query: str) -> list[RetrievedChunk]:
        """Return fused candidates for downstream reranking."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")

        dense_results = self.semantic.retrieve(query)
        lexical_results = self.bm25.retrieve(query, self.candidate_k)

        fused = reciprocal_rank_fusion(
            [
                [chunk.chunk_id for chunk in dense_results],
                [document.chunk_id for document in lexical_results],
            ],
            k0=self.rrf_k0,
            top_k=self.candidate_k,
        )

        results = []
        for item in fused:
            document = self.documents_by_id.get(item.chunk_id)
            if document is None:
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=document.chunk_id,
                    text=document.text,
                    title=document.title,
                    source_url=document.source_url,
                    score=item.score,
                    document_id=document.document_id,
                    chunk_index=document.chunk_index,
                )
            )
        return results

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Return the final top-k results from hybrid retrieval."""
        return self.retrieve_candidates(query)[: self.top_k]

    def close(self) -> None:
        """Release resources owned by the semantic retriever."""
        self.semantic.close()
