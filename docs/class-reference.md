# Class and module reference

This guide documents the logic implemented in the current source tree. The
implemented path covers fetching, chunking, embedding, and indexing. API
serving, retrieval, reranking, answer generation, citation handling,
guardrails, and application entrypoint logic are not implemented yet.

## Configuration

### `Settings`

File: [`src/knowledge_assistant/config.py`](../src/knowledge_assistant/config.py)

`Settings` uses Pydantic Settings to load runtime options from environment
variables and a root `.env` file. It defines the Qdrant endpoint and collection,
embedding model and vector dimension, chunk size and overlap, and a request
timeout value. The module creates a shared `settings` instance used by the
ingestion pipeline.

The request timeout is currently not passed to the fetcher: HTTP fetching uses
a fixed 20-second timeout.

## Ingestion

### `SourceDocument`

File: [`src/knowledge_assistant/ingestion/fetcher.py`](../src/knowledge_assistant/ingestion/fetcher.py)

An immutable dataclass holding the final page URL, its title, and extracted
text.

### `fetch_document(url)`

The fetcher accepts HTTPS URLs only when their hostname is exactly
`docs.python.org` or `fastapi.tiangolo.com`. It requests the page, raises on
HTTP errors, and validates the final URL after redirects to ensure it remains
on an approved HTTPS host. Beautiful Soup removes navigation and other
non-content elements, then extracts text from the page's `main`, `article`, or
body element. Missing or empty readable content raises a `ValueError`.

### `IngestionPipeline`

File: [`src/knowledge_assistant/ingestion/pipeline.py`](../src/knowledge_assistant/ingestion/pipeline.py)

The pipeline wires together an `EmbeddingEncoder`, `IndexManifest`,
`QdrantClient`, and `IncrementalIndexer`, using the shared settings.
`ingest_url(url)` fetches the page, chunks it using the configured chunk
settings, and passes the document and chunks to the indexer. The chunking
version string includes the configured chunk size and overlap so changes to
those settings trigger re-embedding. `close()` closes the Qdrant client.

## Chunking

### `DocumentChunk`

File: [`src/knowledge_assistant/chunking/chunker.py`](../src/knowledge_assistant/chunking/chunker.py)

An immutable record for one chunk. It carries the chunk and document IDs,
document and chunk content hashes, source URL, title, zero-based chunk index,
and text.

### `normalize_text(text)` and `sha256_text(text)`

`normalize_text` collapses runs of whitespace into a single space and trims
the ends. `sha256_text` returns a SHA-256 hexadecimal digest of a string.

### `chunk_document(document, chunk_size, chunk_overlap)`

The function validates that chunk size is positive and overlap is non-negative
and smaller than the chunk size. It normalizes the source text, then slices it
by character count with a step of `chunk_size - chunk_overlap`.

The document ID is a SHA-256 hash of the source URL; the document content hash
is computed from normalized text. Each chunk has its own text hash and a
deterministic UUID derived from the document ID, chunk hash, and occurrence
number. The occurrence number keeps identical chunk text in different
positions from receiving the same ID. Empty normalized text produces no
chunks.

## Embeddings

### `EmbeddingEncoder`

File: [`src/knowledge_assistant/embeddings/encoder.py`](../src/knowledge_assistant/embeddings/encoder.py)

The encoder loads one Sentence Transformers model and checks that its output
dimension matches the configured expected dimension. `embed_documents(texts)`
embeds a sequence of non-blank chunk strings; `embed_query(query)` embeds one
non-blank query string. Both use normalized embeddings and return plain Python
lists. Empty document input returns an empty list; blank input and a model
dimension mismatch raise `ValueError`.

Query embedding exists as a utility, but a retrieval/query flow is not yet
implemented.

## Indexing

### `IndexManifest`

File: [`src/knowledge_assistant/indexing/manifest.py`](../src/knowledge_assistant/indexing/manifest.py)

The manifest stores indexing state in SQLite, defaulting to
`data/manifest.sqlite3`. It creates `documents` and `chunks` tables, enables
foreign keys, and adds indexes for document lookup and status.

`get_document` and `get_chunks` read existing records.
`replace_document_records` writes the document metadata and replaces all its
chunk records in one SQLite transaction. `delete_document_records` deletes a
document and its chunk rows. The manifest is updated by the indexer only after
the corresponding Qdrant vector operations succeed.

### `IncrementalIndexer`

File: [`src/knowledge_assistant/indexing/indexer.py`](../src/knowledge_assistant/indexing/indexer.py)

The indexer coordinates vector creation and synchronization between Qdrant and
the SQLite manifest.

- `_ensure_collection()` creates the configured Qdrant collection if needed,
  using cosine distance and the configured vector dimension.
- `_embed(texts)` avoids calling the embedder for empty input and validates
  the number and dimensions of returned vectors.
- `index_document(document, chunks)` verifies that chunks belong to the
  supplied document and that chunk IDs are unique. It compares current chunks
  with manifest state and reuses vectors when chunk IDs and content hashes
  match. A change to the embedding model or chunking version forces
  re-embedding.
- New or changed vectors are upserted before obsolete vector IDs are deleted.
  The manifest is then replaced with the completed document/chunk state.
- The result reports total, embedded, reused, and deleted chunk counts, plus
  whether the document content is unchanged.

This ordering avoids recording a successful manifest update before Qdrant
operations complete. A failure during vector operations is propagated to the
caller; the manifest is not advanced by that failed call.

## Command-line entrypoint

File: [`scripts/ingest.py`](../scripts/ingest.py)

`main()` creates the pipeline, ingests the fixed Python tutorial URL, prints
the result as formatted JSON, and closes the Qdrant client in a `finally`
block. There is currently no CLI argument parsing or HTTP application
entrypoint; [`src/knowledge_assistant/main.py`](../src/knowledge_assistant/main.py)
is empty.

## Placeholder packages

These packages currently contain only their package initializer and do not
provide working classes or behavior:

- `api`
- `citations`
- `evaluation`
- `generation`
- `guardrails`
- `observability`
- `reranking`
- `retrieval`
