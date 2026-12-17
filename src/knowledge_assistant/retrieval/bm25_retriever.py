"""BM25 keyword-based retrieval over indexed document chunks."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer

@dataclass(frozen=True)
class BM25Document:
    chunk_id: str
    text: str
    title: str
    source_url: str
    document_id: str
    chunk_index: int

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
}

STEMMER = PorterStemmer()

def tokenize(text: str) -> list[str]:
    """Normalize text for BM25 keyword retrieval."""

    tokens = re.findall(r"\b\w+\b", text.lower())

    return [STEMMER.stem(token) for token in tokens if token not in STOPWORDS]


class BM25Retriever:
    """Retrieve documents using BM25 lexical relevance."""

    def __init__(self, documents: Sequence[BM25Document]):
        if not documents:
            raise ValueError("BM25 requires at least one document")

        self.documents = list(documents)
        self._index_by_id = {
            document.chunk_id: index
            for index, document in enumerate(self.documents)
        }

        if len(self._index_by_id) != len(self.documents):
            raise ValueError("Document chunk IDs must be unique")

        tokenized_corpus = [
            tokenize(f"{document.title}\n{document.text}")
            for document in self.documents
            ]        
        
        self.bm25 = BM25Okapi(tokenized_corpus)


    def retrieve(self, query: str, top_k: int = 5) -> list[BM25Document]:
        """Return the top-k documents for a lexical query."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            self.documents[index]
            for index in ranked_indices
            if scores[index] > 0
        ][:top_k]
