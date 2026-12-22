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
from rag_pipeline.domain.embeddings import EmbeddingVector
from rag_pipeline.domain.errors import ErrorCode, PipelineError, PipelineException, PipelineStage
from rag_pipeline.domain.generation import (
    Citation,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
)
from rag_pipeline.domain.primitives import sha256_hex
from rag_pipeline.domain.retrieval import RetrievalQuery, RetrievalResult
from rag_pipeline.domain.status import ProcessingRecord, ProcessingStatus

__all__ = [
    "BlockKind",
    "Citation",
    "Document",
    "DocumentChunk",
    "DocumentMetadata",
    "DocumentSource",
    "EmbeddingVector",
    "ErrorCode",
    "FinishReason",
    "GenerationRequest",
    "GenerationResponse",
    "MetadataAttribute",
    "PipelineError",
    "PipelineException",
    "PipelineStage",
    "ProcessingRecord",
    "ProcessingStatus",
    "RawDocument",
    "RetrievalQuery",
    "RetrievalResult",
    "SourceKind",
    "StructureSpan",
    "sha256_hex",
]
