"""Filter and tokenisation semantics shared by every store (kept identical to the SQL side)."""

import re
from collections.abc import Sequence

from rag_pipeline.domain import DocumentChunk, MetadataFilter, RetrievalQuery

RESERVED_FIELDS = frozenset({"media_type", "language", "source_uri", "tag"})
_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lower-cased ``\\w+`` tokens. The same rule feeds BM25 and the PostgreSQL tsquery."""
    return _TOKEN.findall(text.lower())


def same_value(left: object, right: object) -> bool:
    """Equality that keeps booleans distinct from numbers (as JSON/jsonb does)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return left == right
    return type(left) is type(right) and left == right


def chunk_matches(chunk: DocumentChunk, filters: Sequence[MetadataFilter]) -> bool:
    """Whether ``chunk`` satisfies every filter (AND)."""
    for rule in filters:
        if rule.field == "media_type":
            ok = same_value(chunk.media_type, rule.value)
        elif rule.field == "language":
            ok = same_value(chunk.metadata.language, rule.value)
        elif rule.field == "source_uri":
            ok = same_value(chunk.source_uri, rule.value)
        elif rule.field == "tag":
            ok = isinstance(rule.value, str) and rule.value in chunk.metadata.tags
        else:
            ok = same_value(chunk.metadata.attribute(rule.field), rule.value)
        if not ok:
            return False
    return True


def query_matches(chunk: DocumentChunk, query: RetrievalQuery) -> bool:
    """Document-id and metadata filters, applied before any ranking."""
    if query.document_ids is not None and chunk.document_id not in query.document_ids:
        return False
    return chunk_matches(chunk, query.filters)
