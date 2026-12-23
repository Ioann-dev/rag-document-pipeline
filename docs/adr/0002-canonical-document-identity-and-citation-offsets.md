# 0002. Canonical document identity and citation offsets

**Status:** Accepted

## Context
Citations are only trustworthy if a span can be re-derived from stored data, and re-ingesting an
unchanged document must be a no-op. Raw bytes differ between formats, line endings and parsers.

## Decision
- Parsers produce text that is **normalised once** (NFC, line endings, control characters,
  whitespace). That canonical text is the only thing offsets refer to.
- `document_id = "doc_" + sha256(source_uri \0 content_hash)[:32]`; `chunk_id = "chk_" +
  sha256(document_id \0 index \0 text_hash)[:32]`. `content_hash` is the SHA-256 of canonical text;
  the raw-bytes hash is kept separately and is *not* part of identity.
- Every chunk is an exact slice `content[start_char:end_char]` of its document (the model rejects
  anything else) and carries optional page range and heading path.
- Citations repeat identity, span, page, section and duplicate-source attribution, and the
  citation validator compares them with the evidence actually supplied to the model.

## Consequences
+ Identity is deterministic and content-addressed; unchanged re-ingestion is detected by hash and
  fingerprint (normaliser, chunker and embedder settings).
+ Spans are verifiable against stored text; page numbers survive from PDF extraction.
− Offsets are into *normalised* text, not raw bytes or PDF coordinates; they cannot highlight the
  original file. A change in the normaliser changes identities (hence the fingerprint).

## Alternatives considered
Raw-byte offsets (unstable across formats); random UUIDs (no idempotence); token offsets (tied to a
tokenizer version).
