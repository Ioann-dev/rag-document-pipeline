"""Strict request and response models for the HTTP API.

Requests forbid unknown fields. There is deliberately **no** field for filesystem paths,
provider credentials, connection strings or prompts: remote clients cannot supply them.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DocumentIdPath = Annotated[str, StringConstraints(pattern=r"^doc_[0-9a-f]{32}$")]
TaskIdPath = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
Mode = Literal["vector", "lexical", "hybrid"]
Scalar = str | int | Annotated[float, Field(allow_inf_nan=False)] | bool


class StrictModel(BaseModel):
    """Base for all API models: closed to unknown fields and immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FilterIn(StrictModel):
    """One equality filter (applied before ranking)."""

    field: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    value: Scalar


class SearchRequest(StrictModel):
    """Retrieval request."""

    query: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    top_k: Annotated[int, Field(ge=1, le=100)] | None = None
    mode: Mode | None = None
    filters: Annotated[list[FilterIn], Field(max_length=8)] = []


class QueryRequest(StrictModel):
    """Question-answering request."""

    question: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    top_k: Annotated[int, Field(ge=1, le=50)] | None = None
    mode: Mode | None = None
    filters: Annotated[list[FilterIn], Field(max_length=8)] = []


class SourceRefOut(StrictModel):
    """Another copy of the same chunk text."""

    source_uri: str
    document_id: str
    chunk_id: str


class ComponentOut(StrictModel):
    """One contribution to a fused ranking."""

    retriever: str
    rank: int
    score: float
    score_kind: str


class SearchHit(StrictModel):
    """A retrieved chunk with provenance. ``score`` is only comparable within ``score_kind``."""

    rank: int
    score: float
    score_kind: str
    retriever: str
    source_uri: str
    document_id: str
    chunk_id: str
    title: str | None
    page_start: int | None
    page_end: int | None
    section: list[str]
    start_char: int
    end_char: int
    text: str
    components: list[ComponentOut]
    also_found_in: list[SourceRefOut]


class SearchResponse(StrictModel):
    """Search results."""

    request_id: str
    mode: Mode
    results: list[SearchHit]


class CitationOut(StrictModel):
    """A structurally validated citation."""

    label: int
    source_uri: str
    document_id: str
    chunk_id: str
    title: str | None
    page_start: int | None
    page_end: int | None
    section: list[str]
    start_char: int
    end_char: int
    excerpt: str
    also_found_in: list[SourceRefOut]


class EvidenceOut(StrictModel):
    """A chunk shown to the model."""

    label: int
    source_uri: str
    document_id: str
    chunk_id: str
    score: float
    score_kind: str
    start_char: int
    end_char: int
    page_start: int | None
    page_end: int | None
    section: list[str]
    text: str


class DecisionOut(StrictModel):
    """The evidence policy's verdict on one retrieved chunk."""

    source_uri: str
    chunk_id: str
    rank: int
    score_kind: str
    score: float
    accepted: bool
    reason: str


class UsageOut(StrictModel):
    """Provider-reported token usage."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


class GenerationOut(StrictModel):
    """What generated the answer. ``simulated`` is true for the offline extractive provider."""

    invoked: bool
    model_id: str | None
    simulated: bool | None
    truncated: bool
    usage: UsageOut | None


class QueryResponse(StrictModel):
    """The structured outcome of a question. Only ``status == "answered"`` carries an answer."""

    request_id: str
    status: str
    question: str
    answer: str | None
    citations: list[CitationOut]
    evidence: list[EvidenceOut]
    decisions: list[DecisionOut]
    generation: GenerationOut
    citation_check: Literal["structural"]
    entailment_verified: Literal[False]
    dropped_for_budget: int
    violations: list[str]


class DocumentSummary(StrictModel):
    """An indexed source (its current revision)."""

    document_id: str
    source_uri: str
    content_hash: str
    source_hash: str | None
    chunk_count: int
    fingerprint: str


class DocumentPage(StrictModel):
    """One page of documents, sorted by source URI."""

    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class UploadAccepted(StrictModel):
    """Returned when an upload has been queued."""

    request_id: str
    task_id: str
    filename: str
    status_url: str


class ErrorBody(StrictModel):
    """Every error response has this shape."""

    code: str
    message: str
    request_id: str
    retryable: bool = False
    details: list[dict[str, str]] | None = None


class ErrorResponse(StrictModel):
    """Envelope for errors."""

    error: ErrorBody


class TaskResult(StrictModel):
    """Summary of a finished ingestion (never contains document text or local paths)."""

    source_uri: str | None
    disposition: str
    document_id: str | None
    previous_document_id: str | None
    media_type: str | None
    chunk_count: int
    duplicate_of: str | None
    warnings: list[str]


class TaskView(StrictModel):
    """A background task."""

    task_id: str
    kind: Literal["ingest"]
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: str
    started_at: str | None
    finished_at: str | None
    result: TaskResult | None
    error: ErrorBody | None
