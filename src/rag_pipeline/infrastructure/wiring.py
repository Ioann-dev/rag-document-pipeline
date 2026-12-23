"""Construction of embedders, stores and retrievers from settings (composition root helpers)."""

from collections.abc import Callable

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.embeddings import EmbeddingProvider, HashingEmbeddingProvider
from rag_pipeline.generation import (
    AnthropicMessagesProvider,
    ExtractiveGenerationProvider,
    GenerationProvider,
    OpenAIResponsesProvider,
    RetryPolicy,
)
from rag_pipeline.infrastructure.config import Settings
from rag_pipeline.rag import ContextBudget, EvidencePolicy, RagObserver, RagPipeline
from rag_pipeline.retrieval import (
    BoundedRetriever,
    DuplicateAwareRetriever,
    HybridRetriever,
    LexicalOverlapReranker,
    LexicalRetriever,
    RerankingRetriever,
    Retriever,
    VectorRetriever,
    WeightedRetriever,
)
from rag_pipeline.storage import InMemoryVectorStore, TextSearchStore, VectorStore

_HARD_TOP_K = 100  # RetrievalQuery.top_k upper bound


def build_embedder(
    settings: Settings, *, on_retry: Callable[[], None] | None = None
) -> EmbeddingProvider:
    """The configured embedder. The default is the offline, *lexical* hashing provider."""
    if settings.embedding_provider == "openai":
        from rag_pipeline.embeddings.openai import OpenAIEmbeddingProvider  # noqa: PLC0415

        assert settings.openai_api_key is not None  # noqa: S101 - enforced by Settings
        provider = OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            dimensions=settings.embedding_dimensions,
            base_url=settings.openai_base_url,
            request_timeout=settings.embedding_request_timeout_seconds,
            max_retries=settings.embedding_max_retries,
            max_batch_size=settings.embedding_batch_size,
            max_concurrency=settings.embedding_max_concurrency,
        )
        provider.on_retry = on_retry
        return provider
    return HashingEmbeddingProvider(
        dimensions=settings.embedding_dimensions, max_batch_size=settings.embedding_batch_size
    )


async def open_store(settings: Settings, embedder: EmbeddingProvider) -> VectorStore:
    """Create (and open) the configured store, bound to the embedder's embedding space."""
    if settings.store_backend == "postgres":
        from rag_pipeline.storage.postgres import PostgresVectorStore  # noqa: PLC0415

        assert settings.postgres_dsn is not None  # noqa: S101 - enforced by Settings
        return await PostgresVectorStore(
            settings.postgres_dsn,
            embedder.space,
            min_pool_size=settings.postgres_min_pool_size,
            max_pool_size=settings.postgres_max_pool_size,
            acquire_timeout_seconds=settings.postgres_acquire_timeout_seconds,
            statement_timeout_seconds=settings.postgres_statement_timeout_seconds,
        ).open()
    return InMemoryVectorStore()


def build_retriever(
    settings: Settings,
    embedder: EmbeddingProvider,
    store: VectorStore,
    *,
    mode: str | None = None,
) -> Retriever:
    """Vector, lexical or hybrid retrieval, optionally reranked and duplicate-collapsed."""
    selected = mode or settings.retrieval_mode
    # Inner retrievers only get the hard model cap; the caller's limits are enforced once,
    # outermost, so internal candidate pools are never rejected.
    limits = {"max_query_chars": settings.max_query_chars, "max_top_k": _HARD_TOP_K}
    vector = VectorRetriever(embedder, store, **limits)
    retriever: Retriever = vector
    if selected in ("lexical", "hybrid"):
        if not isinstance(store, TextSearchStore):
            raise PipelineException.of(
                ErrorCode.CONFIGURATION,
                PipelineStage.CONFIG,
                f"retrieval mode {selected!r} needs a store with text search",
            )
        lexical = LexicalRetriever(store, **limits)
        retriever = lexical
        if selected == "hybrid":
            retriever = HybridRetriever(
                [
                    WeightedRetriever("vector", vector, settings.hybrid_vector_weight),
                    WeightedRetriever("lexical", lexical, settings.hybrid_lexical_weight),
                ],
                rrf_k=settings.rrf_k,
            )
    if settings.rerank:
        retriever = RerankingRetriever(retriever, LexicalOverlapReranker())
    if settings.collapse_duplicates:
        retriever = DuplicateAwareRetriever(retriever)
    return BoundedRetriever(
        retriever, max_query_chars=settings.max_query_chars, max_top_k=settings.max_top_k
    )


def build_generator(
    settings: Settings, *, on_retry: Callable[[], None] | None = None
) -> GenerationProvider:
    """The configured generation provider. The default is the offline, *simulated* one."""
    policy = RetryPolicy(
        max_retries=settings.generation_max_retries,
        request_timeout=settings.generation_request_timeout_seconds,
        on_retry=on_retry,
    )
    if settings.generation_provider == "openai":
        assert settings.openai_api_key is not None  # noqa: S101 - enforced by Settings
        return OpenAIResponsesProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_generation_model,
            base_url=settings.openai_base_url,
            policy=policy,
            max_concurrency=settings.generation_max_concurrency,
        )
    if settings.generation_provider == "anthropic":
        assert settings.anthropic_api_key is not None  # noqa: S101 - enforced by Settings
        return AnthropicMessagesProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            base_url=settings.anthropic_base_url,
            policy=policy,
            max_concurrency=settings.generation_max_concurrency,
        )
    return ExtractiveGenerationProvider()


def build_evidence_policy(settings: Settings, embedder: EmbeddingProvider) -> EvidencePolicy:
    """Evidence rules: kind-specific defaults for the embedder, overridden by explicit settings."""
    base = EvidencePolicy.for_embedding_kind(embedder.space.kind)
    return base.model_copy(
        update={
            "min_cosine": (
                settings.evidence_min_cosine
                if settings.evidence_min_cosine is not None
                else base.min_cosine
            ),
            "min_term_coverage": settings.evidence_min_term_coverage,
            "min_lexical_relative": settings.evidence_min_lexical_relative,
            "min_rerank": settings.evidence_min_rerank,
            "min_supporting_signals": settings.evidence_min_signals,
            "min_evidence_chunks": settings.evidence_min_chunks,
            "min_stopword_ratio": settings.evidence_min_stopword_ratio,
        }
    )


def build_rag_pipeline(
    settings: Settings,
    embedder: EmbeddingProvider,
    store: VectorStore,
    generator: GenerationProvider,
    *,
    mode: str | None = None,
    observer: RagObserver | None = None,
) -> RagPipeline:
    """A fully wired :class:`RagPipeline`. Reranking, if enabled, is a pipeline stage."""
    retriever = build_retriever(
        settings.model_copy(update={"rerank": False}), embedder, store, mode=mode
    )
    return RagPipeline(
        retriever=retriever,
        generator=generator,
        policy=build_evidence_policy(settings, embedder),
        budget=ContextBudget(
            max_contexts=settings.rag_max_contexts,
            max_context_tokens=settings.rag_max_context_tokens,
        ),
        reranker=LexicalOverlapReranker() if settings.rerank else None,
        max_query_chars=settings.max_query_chars,
        candidate_pool=min(settings.rag_candidate_pool, settings.max_top_k),
        max_output_tokens=settings.max_output_tokens,
        generation_timeout_seconds=settings.rag_deadline_seconds,
        observer=observer,
        provider_label=settings.generation_provider,
    )
