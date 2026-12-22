"""Immutable, validated domain contracts shared by every pipeline stage."""

from rag_pipeline.domain.documents import (
    BlockKind,
    Document,
    DocumentChunk,
    DocumentMetadata,
    DocumentSource,
    MetadataAttribute,
    RawDocument,
    SourceKind,
    StructureSpan,
)
from rag_pipeline.domain.embeddings import EmbeddingKind, EmbeddingSpace, EmbeddingVector
from rag_pipeline.domain.errors import ErrorCode, PipelineError, PipelineException, PipelineStage
from rag_pipeline.domain.generation import (
    Citation,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    TokenUsage,
)
from rag_pipeline.domain.primitives import sha256_hex
from rag_pipeline.domain.retrieval import (
    MetadataFilter,
    RetrievalQuery,
    RetrievalResult,
    ScoreComponent,
    ScoreKind,
    SourceRef,
)
from rag_pipeline.domain.status import ProcessingRecord, ProcessingStatus

__all__ = [
    "BlockKind",
    "Citation",
    "Document",
    "DocumentChunk",
    "DocumentMetadata",
    "DocumentSource",
    "EmbeddingKind",
    "EmbeddingSpace",
    "EmbeddingVector",
    "ErrorCode",
    "FinishReason",
    "GenerationRequest",
    "GenerationResponse",
    "MetadataAttribute",
    "MetadataFilter",
    "PipelineError",
    "PipelineException",
    "PipelineStage",
    "ProcessingRecord",
    "ProcessingStatus",
    "RawDocument",
    "RetrievalQuery",
    "RetrievalResult",
    "ScoreComponent",
    "ScoreKind",
    "SourceKind",
    "SourceRef",
    "StructureSpan",
    "TokenUsage",
    "sha256_hex",
]
