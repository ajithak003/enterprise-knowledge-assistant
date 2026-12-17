import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient
from knowledge_assistant.config import settings
from knowledge_assistant.retrieval.corpus_loader import load_corpus

client = QdrantClient(url=settings.qdrant_url)

try:
    corpus = load_corpus(client, settings.qdrant_collection)
    print("Total valid chunks loaded:", len(corpus))
    print("Unique chunk IDs:", len({item.chunk_id for item in corpus}))
    print("Sample title:", corpus[0].title)
finally:
    client.close()