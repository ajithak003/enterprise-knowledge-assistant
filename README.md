# Enterprise Knowledge Assistant

A Python-based document ingestion and vector-indexing foundation for an
enterprise knowledge assistant. The current implementation fetches approved
public documentation pages, normalizes and chunks their text, embeds the
chunks, and synchronizes them with Qdrant. A local SQLite manifest tracks
indexed documents and supports incremental updates.

> **Current scope:** this repository currently implements ingestion and
> indexing. It does not yet provide a query API, retrieval/reranking flow,
> answer generation, or a web interface. The corresponding package and app
> directories are placeholders.

For details on the logic in each implemented class and module, see the
[class and module reference](docs/class-reference.md).

## How it works

1. `scripts/ingest.py` selects a Python documentation URL.
2. The fetcher permits HTTPS pages only from `docs.python.org` and
   `fastapi.tiangolo.com`, checks the final URL after redirects, and extracts
   readable page text and metadata.
3. The chunker normalizes whitespace and creates overlapping character-based
   chunks with deterministic IDs and content hashes.
4. Sentence Transformers creates normalized vectors.
5. The indexer upserts new or changed vectors to Qdrant, removes obsolete
   vectors, and updates the SQLite manifest after the vector operations
   succeed.

## Requirements

- Python 3.12 or 3.13
- Docker, to run Qdrant locally, or another reachable Qdrant instance

## Setup

Create and activate a virtual environment, then install the project and its
development dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Start a local Qdrant instance in another terminal if you do not already have
one:

```bash
docker run --rm -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

The application defaults to `http://localhost:6333`. To override settings,
create a `.env` file in the repository root. Supported settings include:

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_COLLECTION` | `enterprise_knowledge` | Collection to index into |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence Transformers model |
| `EMBEDDING_DIMENSION` | `384` | Expected vector dimension |
| `CHUNK_SIZE` | `800` | Chunk length in characters |
| `CHUNK_OVERLAP` | `120` | Overlap between adjacent chunks |
| `REQUEST_TIMEOUT_SECONDS` | `20.0` | Declared timeout setting; fetching currently uses a fixed 20-second timeout |

The embedding model is loaded by Sentence Transformers and may be downloaded
the first time the ingestion pipeline runs.

## Ingest a documentation page

Run:

```bash
python scripts/ingest.py
```

The script currently ingests
`https://docs.python.org/3/tutorial/index.html` and prints a JSON summary with
chunk totals, embedded/reused chunk counts, deleted chunks, and whether the
document was unchanged. The source URL is currently hard-coded in the script;
it is not accepted as a command-line argument.

The SQLite index manifest is stored at `data/manifest.sqlite3` by default.
Qdrant stores the chunk vectors and payloads, including source URL, title,
chunk text, and indexing-version metadata.

## Tests

Run the unit tests with:

```bash
pytest
```

The current tests cover fetching and extraction, chunking, embedding behavior,
manifest persistence, and incremental indexing. The integration and regression
test directories do not yet contain test cases.

## Repository layout

```text
src/knowledge_assistant/
  chunking/       Text normalization and chunk construction
  embeddings/     Sentence Transformers encoder
  indexing/       Qdrant synchronization and SQLite manifest
  ingestion/      Approved-URL fetcher and ingestion orchestration
  api/            Placeholder; no API implementation yet
  retrieval/      Placeholder; no retrieval implementation yet
  reranking/      Placeholder; no reranking implementation yet
  generation/     Placeholder; no answer-generation implementation yet
  citations/      Placeholder
  guardrails/     Placeholder
  evaluation/     Placeholder
scripts/
  ingest.py       Ingests the currently configured fixed documentation URL
docs/
  class-reference.md
```