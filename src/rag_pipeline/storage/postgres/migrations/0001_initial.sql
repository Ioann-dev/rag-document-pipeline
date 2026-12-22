-- 0001_initial: documents (with revisions), chunks, embeddings, full-text index, index config.
-- Forward-only. Editing an applied migration is detected by checksum and refused.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row: the embedding space this database is bound to. Vectors of any other space are
-- rejected by the application, and a CHECK constraint on chunks.embedding is added when the
-- space is first registered.
CREATE TABLE index_config (
    singleton        boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    provider         text    NOT NULL,
    model            text    NOT NULL,
    dimensions       integer NOT NULL CHECK (dimensions > 0),
    kind             text    NOT NULL,
    vector_model_id  text    NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);

-- Every revision of every source. Exactly one revision per source is current; superseded
-- revisions keep their row (a revision log) but never their chunks.
CREATE TABLE documents (
    document_id    text PRIMARY KEY CHECK (document_id ~ '^doc_[0-9a-f]{32}$'),
    source_uri     text    NOT NULL,
    revision       integer NOT NULL CHECK (revision >= 1),
    is_current     boolean NOT NULL,
    content_hash   text    NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    source_hash    text    CHECK (source_hash IS NULL OR source_hash ~ '^[0-9a-f]{64}$'),
    media_type     text,
    language       text,
    title          text,
    author         text,
    tags           text[]  NOT NULL DEFAULT '{}',
    attributes     jsonb   NOT NULL DEFAULT '{}'::jsonb,
    warnings       text[]  NOT NULL DEFAULT '{}',
    content_chars  integer NOT NULL CHECK (content_chars > 0),
    fingerprint    text    NOT NULL,
    indexed_at     timestamptz NOT NULL DEFAULT now(),
    superseded_at  timestamptz
);
CREATE UNIQUE INDEX documents_one_current_per_source ON documents (source_uri) WHERE is_current;
CREATE INDEX documents_source_uri_idx ON documents (source_uri);
CREATE INDEX documents_tags_idx ON documents USING gin (tags);
CREATE INDEX documents_attributes_idx ON documents USING gin (attributes jsonb_path_ops);

-- Chunks are exact slices of canonical document text: start_char/end_char are character
-- offsets into the canonical text and must match the stored text length.
CREATE TABLE chunks (
    chunk_id     text PRIMARY KEY CHECK (chunk_id ~ '^chk_[0-9a-f]{32}$'),
    document_id  text    NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
    chunk_index  integer NOT NULL CHECK (chunk_index >= 0),
    text         text    NOT NULL,
    text_hash    text    NOT NULL CHECK (text_hash ~ '^[0-9a-f]{64}$'),
    start_char   integer NOT NULL CHECK (start_char >= 0),
    end_char     integer NOT NULL,
    page_start   integer CHECK (page_start >= 1),
    page_end     integer CHECK (page_end >= 1),
    section      text[]  NOT NULL DEFAULT '{}',
    embedding    vector  NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
    UNIQUE (document_id, chunk_index),
    CHECK (end_char > start_char AND end_char - start_char = char_length(text))
);
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX chunks_text_hash_idx ON chunks (text_hash);
