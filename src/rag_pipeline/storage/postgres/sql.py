"""Pure SQL construction for PostgreSQL retrieval (no I/O; unit-testable without a database).

Every user-controlled value travels as a bound parameter. The only text interpolated into
SQL is fixed fragments defined in this module and the *names* of generated parameters.
"""

import json
from typing import Any

from rag_pipeline.domain import RetrievalQuery
from rag_pipeline.storage.filters import tokenize

CHUNK_COLUMNS = """
    c.chunk_id, c.document_id, c.chunk_index, c.text, c.text_hash, c.start_char, c.end_char,
    c.page_start, c.page_end, c.section,
    d.source_uri, d.title, d.author, d.language, d.media_type, d.tags, d.attributes
"""


def vector_literal(values: tuple[float, ...]) -> str:
    """Text form accepted by pgvector (``[1.0,2.0]``); always passed as a bound parameter."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def build_filters(query: RetrievalQuery) -> tuple[str, dict[str, Any]]:
    """``AND``-joined WHERE fragments for document-id and metadata filters, plus parameters.

    Semantics mirror :func:`rag_pipeline.storage.filters.chunk_matches` exactly: equality that
    keeps booleans distinct from numbers, ``tag`` as membership, and a text field compared with
    a non-string value matches nothing.
    """
    clauses: list[str] = ["d.is_current"]
    params: dict[str, Any] = {}
    if query.document_ids is not None:
        clauses.append("d.document_id = ANY(%(document_ids)s)")
        params["document_ids"] = sorted(query.document_ids)
    for index, rule in enumerate(query.filters):
        name = f"f{index}"
        text_column = {
            "media_type": "d.media_type",
            "language": "d.language",
            "source_uri": "d.source_uri",
        }.get(rule.field)
        if text_column is not None:
            if isinstance(rule.value, str):
                clauses.append(f"{text_column} = %({name})s")
                params[name] = rule.value
            else:
                clauses.append("FALSE")
        elif rule.field == "tag":
            if isinstance(rule.value, str):
                clauses.append(f"%({name})s = ANY(d.tags)")
                params[name] = rule.value
            else:
                clauses.append("FALSE")
        else:
            clauses.append(f"d.attributes @> %({name})s::jsonb")
            params[name] = json.dumps({rule.field: rule.value})
    return " AND ".join(clauses), params


def vector_search_sql(
    query: RetrievalQuery, vector: tuple[float, ...]
) -> tuple[str, dict[str, Any]]:
    """Exact cosine search. ``score = 1 - cosine_distance``; ties break on ``chunk_id``."""
    where, params = build_filters(query)
    params |= {"vec": vector_literal(vector), "min_score": query.min_score, "k": query.top_k}
    # Interpolated: constant column list and WHERE fragments built from fixed column names and
    # index-derived placeholder names. Every user value is a bound parameter (see build_filters).
    sql = f"""
        SELECT {CHUNK_COLUMNS}, 1 - (c.embedding <=> %(vec)s::vector) AS score
        FROM chunks c JOIN documents d ON d.document_id = c.document_id
        WHERE {where}
          AND 1 - (c.embedding <=> %(vec)s::vector) >= %(min_score)s
        ORDER BY c.embedding <=> %(vec)s::vector ASC, c.chunk_id ASC
        LIMIT %(k)s
    """  # noqa: S608  # nosec B608
    return sql, params


def text_query(text: str) -> str | None:
    """OR-combined ``tsquery`` text from word tokens only, or ``None`` if there are none.

    Tokens contain only ``\\w`` characters, so no tsquery operator can be injected; the string
    is additionally passed as a bound parameter.
    """
    tokens = sorted(set(tokenize(text)))
    return " | ".join(tokens) if tokens else None


def text_search_sql(query: RetrievalQuery, tsquery: str) -> tuple[str, dict[str, Any]]:
    """Full-text search with ``ts_rank``; only chunks matching at least one term."""
    where, params = build_filters(query)
    params |= {"tsq": tsquery, "k": query.top_k}
    # Interpolated: constant column list and WHERE fragments built from fixed column names and
    # index-derived placeholder names. Every user value is a bound parameter (see build_filters).
    sql = f"""
        WITH q AS (SELECT to_tsquery('simple', %(tsq)s) AS query)
        SELECT {CHUNK_COLUMNS}, ts_rank(c.tsv, q.query) AS score
        FROM chunks c JOIN documents d ON d.document_id = c.document_id CROSS JOIN q
        WHERE {where} AND c.tsv @@ q.query
        ORDER BY score DESC, c.chunk_id ASC
        LIMIT %(k)s
    """  # noqa: S608  # nosec B608
    return sql, params
