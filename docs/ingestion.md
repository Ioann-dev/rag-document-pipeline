# Document ingestion

This document describes how local documents become canonical text, chunks and index
entries, which guarantees hold, and where the limits of those guarantees are.

> Everything here is offline. Parsing, normalisation, chunking, hashing, deduplication
> and the ingestion lifecycle are real. By default, embeddings are **lexical** hashed word counts
> and generated answers are a **simulation** that quotes extracted text; semantic embeddings
> (OpenAI) and live generation are optional and are described in [retrieval.md](retrieval.md) and
> [generation.md](generation.md).

## Pipeline

```mermaid
flowchart LR
    FS[(Local files under one root)] --> D[discover<br/>sorted, bounded, explicit recursion]
    D --> L[LocalFileLoader<br/>confinement + signature check]
    L -->|RawDocument bytes + provenance| P[CompositeParser<br/>PDF / DOCX / Markdown / text]
    P -->|normalised text + structure + hashes| C[Chunker<br/>fixed / paragraph / sentence / heading]
    C -->|exact slices| E[Embedder<br/>SIMULATED]
    E --> S[(Vector store<br/>in-memory)]
    R[(IngestionRegistry)] <--> SV{{IngestionService}}
    L -.-> SV
    SV -->|IngestionReport| O[CLI / caller]
```

`IngestionService` runs two phases:

```mermaid
sequenceDiagram
    participant Caller
    participant Svc as IngestionService
    participant Prep as prepare (concurrent, bounded)
    participant Idx as store + registry
    Caller->>Svc: ingest(locations)
    Svc->>Prep: one task per location (semaphore, per-document deadline)
    Note over Prep: load, parse, chunk, embed. The index is never touched.
    loop in input order
        Svc->>Prep: await task i
        Svc->>Idx: commit i (upsert new chunks, then delete stale ones)
        Note over Idx: a failure rolls back chunks added by this commit
    end
    Svc-->>Caller: IngestionReport (one outcome per location)
```

Splitting *prepare* from *commit* gives three properties: documents are processed
concurrently, **commit order is the input order** (so "which file is the original of a
duplicate" never depends on timing), and a failed document cannot leave a half-written
index.

## Supported formats

| Format | Extension(s) | Parser | Dependency | Structure recovered |
| --- | --- | --- | --- | --- |
| Plain text | `.txt` | `PlainTextParser` | core | paragraphs |
| Markdown | `.md`, `.markdown` | `MarkdownParser` | core | ATX headings (with heading paths), paragraphs, lists, pipe tables, fenced code; first H1 becomes the title |
| PDF | `.pdf` | `PdfParser` | `pypdf` (extra `pdf`) | one block per text-bearing page with its page number; title/author/page count |
| DOCX | `.docx` | `DocxParser` | `python-docx` (extra `docx`) | headings (Title/Heading N styles), paragraphs, list items, tables (rows as `a \| b`), core properties |

Install extras with `uv sync --extra documents` (or `pip install 'rag-document-pipeline[pdf,docx]'`).
Without an extra, the core install and the offline demo work unchanged; a PDF/DOCX then
yields a typed `dependency_missing` error naming the extra.

**Deliberately unsupported**: OCR (never performed), legacy `.doc`, scanned/image-only
documents, PDF forms/annotations/attachments, DOCX headers/footers/footnotes/text boxes/
nested tables, HTML, and any remote fetching.

### Typed failures

| Condition | `ErrorCode` | Stage |
| --- | --- | --- |
| Unsupported extension | `unsupported` | load |
| Extension/signature mismatch (e.g. `.txt` that is a PDF) | `invalid_input` | load |
| Hidden/sensitive path, traversal, symlink, special file | `access_denied` | load |
| Empty file / PDF with no text and no images / DOCX with no text | `empty` | load / parse |
| Encrypted PDF, encrypted DOCX archive entries, OLE-container "DOCX" | `encrypted` | parse |
| Malformed PDF/DOCX/archive | `corrupted` | parse |
| Image-only PDF/DOCX (text layer absent) | `unsupported` ("OCR is not performed") | parse |
| Size, page, entry, expansion, ratio, text, chunk-count limits | `limit_exceeded` | load / parse / chunk |
| Parser deadline | `timeout` (retryable) | pipeline |
| Missing optional dependency | `dependency_missing` | parse |
| Unexpected exception in a collaborator | `internal` (type name only) | pipeline |

## Normalisation and canonical text

`normalize_text` (version `NORMALIZATION_VERSION = "1"`) is deterministic and idempotent:

1. Line breaks: CRLF, CR, VT, NEL, U+2028 become `\n`; form feed and U+2029 become a blank line.
2. Invalid control characters (C0/C1 except tab/newline) and U+FEFF are removed and counted
   (a warning is attached to the document).
3. Unicode NFC.
4. Trailing spaces/tabs on each line are removed; three or more newlines collapse to one blank line.
5. Leading/trailing whitespace of the whole text is trimmed.

Preserved on purpose: indentation and internal spacing, tabs, NBSP, zero-width joiners and
non-joiners (needed by Persian, Indic scripts and emoji sequences), bidirectional marks and all
scripts. A NUL byte in a text file is **rejected** (it signals binary content), not stripped.

PDF and DOCX blocks are normalised one by one and joined with a blank line, so a paragraph
break in the canonical text is always exactly `\n\n`.

## Document identity and hashes

| Value | Definition | Changes when |
| --- | --- | --- |
| `source_hash` | SHA-256 of the **original file bytes** | any byte changes |
| `content_hash` | SHA-256 of the exact canonical `Document.content` (UTF-8) | canonical text changes |
| `document_id` | `"doc_" + sha256(source_uri + NUL + content_hash)[:32]` | URI or canonical text changes |
| `chunk_id` | `"chk_" + sha256(document_id + NUL + index + NUL + text_hash)[:32]` | document, position or chunk text changes |

`source_hash` and `content_hash` are never interchangeable: they use different functions
(`sha256_bytes_hex` vs `sha256_hex`) and are different fields. A CRLF file and its LF twin have
different `source_hash` but the same `content_hash`.

**Intentional identity changes** (these are features, not accidents):

- *Source revision*: editing a file changes `content_hash`, therefore `document_id` and all
  `chunk_id`s. The URI is stable, so the service replaces the old version and reports
  `previous_document_id`.
- *Normalisation change*: bumping `NORMALIZATION_VERSION` changes canonical text for affected
  documents and re-identifies them. The version is part of the pipeline fingerprint, so a
  repeat ingestion rewrites them instead of reporting `unchanged`.
- *Chunking or embedding change*: the `document_id` stays, but chunk ids change; the
  fingerprint (strategy, size, overlap, embedder model/dimensions) makes the service re-index
  and delete the stale chunks.
- *Metadata and warnings* do not affect identity. Two files with the same URI and canonical
  text are the same document.
- Moving a file changes its URI and therefore its identity (provenance is part of identity).

## Source coordinates and provenance

- **Canonical offsets.** `DocumentChunk.start_char/end_char`, `Citation.start_char/end_char`
  and `StructureSpan` offsets are character offsets into `Document.content` (the normalised
  text). `chunk.text == document.content[start_char:end_char]` always holds and is enforced.
- **They are not raw offsets.** They are *not* byte offsets into the file, and for PDF/DOCX they
  are not offsets into the original XML or content streams. Normalisation, text extraction and
  block joining all change positions; no reverse mapping to raw bytes is attempted or claimed.
- **Structural mapping.** `Document.structure` maps canonical ranges to blocks:
  `kind` (heading/paragraph/list/table/code), `page` (PDF, 1-based), `heading_path` and heading
  `level`. Chunks derive `page_start`, `page_end` and `section` from it; citations copy them.
  A DOCX has no page numbers because pagination is a rendering concern.
- **URIs.** `LocalFileLoader` produces root-relative URIs such as `file:///reports/q1.pdf`.
  The absolute root is never part of a URI, error, report or metadata, so identities are
  stable across machines and checkouts. File name and size are kept as metadata attributes.

## Chunking strategies

All strategies emit exact canonical slices with contiguous indexes, never truncate, and raise
`limit_exceeded` (never silently stop) when a document would exceed `max_chunks_per_document`.

| Strategy | Unit | Behaviour |
| --- | --- | --- |
| `fixed` | characters | sliding window, may cut words (compatibility, default) |
| `paragraph` | blank-line paragraphs | greedy packing up to `chunk_size` |
| `sentence` | sentences | greedy packing; heuristic splitter |
| `heading` | sections | never crosses a heading; packs paragraphs inside each section |

Oversize handling is hierarchical and total: a paragraph longer than `chunk_size` is split
into sentences; a sentence still longer is split into whitespace-preferring windows; a single
token longer than the window is hard-split. Overlap between packed chunks is whole-unit (the
trailing units of the previous chunk whose extent is at most `chunk_overlap`), and each chunk
always includes at least one new unit. A heading directly followed by another heading merges
forward so heading-only chunks are avoided.

Sentence limits: the splitter is rule-based (terminators followed by whitespace, a period is
ignored before a lower-case word, CJK terminators need no space). It over-splits after
abbreviations such as "Dr." and does not understand every script's conventions.

Chunks containing no letter or digit (for example a lone `---`) are not embedded; the report
counts them in `chunks_not_indexed` rather than hiding them.

## Deduplication and lifecycle

```mermaid
stateDiagram-v2
    [*] --> Parsed: load + parse ok
    Parsed --> Unchanged: same URI, same document_id, same fingerprint
    Parsed --> Indexed: URI never seen
    Parsed --> Updated: URI seen, content or fingerprint changed
    Parsed --> Failed: any error before commit
    Indexed --> [*]
    Updated --> [*]
    Unchanged --> [*]
    Failed --> [*]: previous version (if any) untouched
```

- **Exact duplicate detection**: during commit the registry is searched for another source with
  the same `source_hash` (`identical_bytes`) or, failing that, the same `content_hash`
  (`identical_text`). The earliest-registered match is reported as `duplicate_of`.
- **Duplicates are flagged, not discarded.** Both sources stay indexed under their own URI and
  document id, so citations keep their true provenance. If you prefer one copy in the index,
  filter on `duplicate_of` in the report; automatic suppression is a later design decision.
- **Idempotence.** Re-ingesting unchanged content parses the file (to learn its hash) but does
  not chunk, embed or write.
- **Updates are write-new-then-delete-old.** New chunks are upserted first; stale chunk ids are
  then deleted. On any failure (including cancellation) chunks that this commit added are
  removed and the previous version stays searchable.
- **Not implemented**: approximate/near-duplicate or semantic dedup, persistent registry,
  tombstoning of files deleted from disk (use `IngestionService.remove`).

## Resource limits

| Setting (`RAG_*`) | Default | Enforced by |
| --- | --- | --- |
| `MAX_DOCUMENT_BYTES` | 1 MiB (max 10 MiB) | loader: `fstat` size and bounded read |
| `MAX_EXTRACTED_CHARS` | 2,000,000 | parsers: after/while extracting |
| `MAX_PDF_PAGES` | 500 | PDF parser, before any page is read |
| `MAX_DOCX_ENTRIES` | 1000 | DOCX archive inspection |
| `MAX_DOCX_UNCOMPRESSED_BYTES` | 50 MiB | sum of declared entry sizes |
| `MAX_COMPRESSION_RATIO` | 100 | per entry, for entries of at least 100 kB |
| `MAX_CHUNKS_PER_DOCUMENT` | 5000 | chunkers |
| `MAX_BATCH_FILES` | 1000 | discovery and batch size |
| `MAX_DIRECTORY_DEPTH` | 8 | discovery |
| `MAX_CONCURRENCY` | 4 | ingestion semaphore |
| `DOCUMENT_TIMEOUT_SECONDS` | 60 | per-document deadline |
| `EMBEDDING_BATCH_SIZE` | 32 | embedding calls |

Every limit is bounded in `Settings`, so configuration cannot disable a safeguard.

## Security model

Every document is untrusted input.

| Threat | Control | Where tested |
| --- | --- | --- |
| Directory traversal, absolute paths outside the root | lexical confinement to the resolved root | `test_local_loader.py::TestConfinement` |
| Symlink escapes and loops | components checked with `lstat`; symlinks refused; final open uses `O_NOFOLLOW`; discovery never follows | same, `TestDiscovery` |
| Special files (FIFO, device) | `fstat` must be a regular file; `O_NONBLOCK` open | `test_special_files_are_not_read` |
| Swap between check and use | descriptor is checked with `fstat`; reads bounded at `max_bytes + 1` | `TestLoaderRaces` |
| Reading secrets by accident | hidden files/dirs, `.env*`, keys, certificates and names containing `secret`/`credential`/`password`/`api_key` are refused | `test_hidden_and_sensitive_files_are_denied` |
| Disguised files | extension must be supported and the signature must match; binary magic in a text file is rejected | `test_unsupported_and_mismatched_files` |
| Zip bombs | entry count, declared total size and per-entry ratio are checked **before** any XML is parsed; Python's zip reader caps reads at the declared size | `TestDocx` limit tests |
| Huge text/page counts | page limit before extraction, extracted-text limit | `test_page_limit_boundary` |
| Macros, JavaScript, external references, embedded objects | never executed or fetched; reported as warnings | `test_images_macros_embeddings_and_external_references_are_reported` |
| Secret leakage | errors carry only root-relative URIs and fixed messages; library exception text is never forwarded; unexpected exceptions expose only their type name; logs contain no document text or paths | `test_unexpected_collaborator_errors...`, `test_logs_never_contain...` |
| Slow parser | parsing runs in a worker thread under a per-document deadline | `test_document_deadline...` |

### What this is not

**In-process parsing and cooperative timeouts are not a security sandbox.** A hostile file can
still exploit a bug in `pypdf`, `python-docx`, `lxml` or the interpreter, exhaust memory
before a limit triggers, or burn CPU: a timed-out parser thread **cannot be interrupted** and
runs to completion in the background (only the document is reported as failed). For hostile
inputs, run ingestion in a separate low-privilege process or container with OS-level memory,
CPU and filesystem limits. The container deployment ([docker.md](docker.md)) adds a non-root user,
dropped capabilities and memory/CPU limits, which contain a compromised parser but do not make
hostile files safe to parse. Metadata extracted from documents
(titles, authors, dates) can contain personal data and is retained as-is after sanitising.

## Examples

```bash
uv sync --extra documents
uv run rag-pipeline-ingest examples/ --recursive --strategy heading --chunk-size 400
uv run rag-pipeline-ingest report.pdf --strategy paragraph --query "what does page 2 cover?"
uv run rag-pipeline-ingest ./docs --recursive --report-json report.json --show-chunks 0
```

```python
import asyncio
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.local import build_local_pipeline


async def main() -> None:
    settings = Settings(chunk_strategy="paragraph", chunk_size=500)
    pipeline = build_local_pipeline(settings, "./docs", preview_chunks=2)
    found = await pipeline.loader.discover(recursive=True)
    report = await pipeline.service.ingest(found.locations)
    print(report.summary())


asyncio.run(main())
```

CLI exit codes: `0` success, `2` at least one document failed (the rest were indexed),
`1` fatal error (bad configuration, missing path, batch limit exceeded).

## Limitations and trade-offs

- Canonical offsets only; no mapping back to raw bytes or PDF coordinates.
- PDF text order and spacing depend on `pypdf` heuristics; multi-column layouts, tables in PDFs
  and RTL/complex scripts can extract imperfectly. PDF headings are not detected.
- DOCX page numbers do not exist; nested tables, text boxes and headers/footers are skipped.
- The registry and index are in memory: nothing survives the process.
- Commit is sequential by design (determinism over throughput); embeddings are computed
  concurrently, but the index write path is single-file.
- Parsing in threads keeps the event loop responsive but does not isolate hostile input.
- The ratio check ignores entries under 100 kB and trusts declared sizes (reads are capped
  by the zip reader, but headers can lie about *compressed* sizes).
- Discovery sorts by Unicode code point of the relative path; locale-aware order is not used.
- The `file:///relative` URI form is root-relative, so two different roots share a URI
  namespace; use separate registries per root.
