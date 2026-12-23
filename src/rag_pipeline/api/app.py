"""The FastAPI application: a single-tenant reference API over the RAG pipeline.

Boundaries enforced here (see docs/api.md):

* every ``/api/v1`` route requires a bearer token (constant-time check); ``/health`` and
  ``/ready`` are unauthenticated and return only a status word;
* clients can upload a document and ask questions; they cannot name server paths, choose
  providers or models, supply credentials or connection strings, or alter prompts;
* uploads are bounded, written to private temporary files, ingested through the same loader,
  parsers and limits as the CLI, and the temporary files are always removed;
* background work runs on a bounded queue with a fixed worker pool and per-task deadlines;
* every failure uses one error envelope; logs carry route templates and ids only.
"""

import asyncio
import logging
import os
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Query, Request, Response, UploadFile
from fastapi import Path as PathParam
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError

from rag_pipeline.api.admission import AuthLockout, RateLimiter
from rag_pipeline.api.errors import ApiError, install_error_handlers, request_id_of, status_for
from rag_pipeline.api.middleware import RequestContextMiddleware
from rag_pipeline.api.models import (
    CitationOut,
    ComponentOut,
    DecisionOut,
    DocumentIdPath,
    DocumentPage,
    DocumentSummary,
    ErrorResponse,
    EvidenceOut,
    FilterIn,
    GenerationOut,
    Mode,
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SourceRefOut,
    TaskIdPath,
    TaskResult,
    TaskView,
    UploadAccepted,
    UsageOut,
)
from rag_pipeline.api.security import TokenVerifier
from rag_pipeline.api.tasks import Job, QueueFullError, ShuttingDownError, TaskManager
from rag_pipeline.api.uploads import remove_quietly, safe_upload_name, spool_upload
from rag_pipeline.domain import (
    Citation,
    ErrorCode,
    MetadataFilter,
    PipelineError,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
    SourceRef,
)
from rag_pipeline.embeddings import EmbeddingProvider
from rag_pipeline.execution import with_timeout
from rag_pipeline.generation import GenerationProvider
from rag_pipeline.infrastructure.config import Settings
from rag_pipeline.infrastructure.local import build_local_pipeline
from rag_pipeline.infrastructure.wiring import (
    build_embedder,
    build_generator,
    build_rag_pipeline,
    build_retriever,
    open_store,
)
from rag_pipeline.ingestion import IngestionService
from rag_pipeline.ingestion.report import DocumentOutcome
from rag_pipeline.observability import (
    InstrumentedEmbeddingProvider,
    InstrumentedGenerationProvider,
    Telemetry,
)
from rag_pipeline.rag import EvidenceItem, RagAnswer, RagPipeline, TerminationReason
from rag_pipeline.retrieval import Retriever
from rag_pipeline.storage import VectorStore

logger = logging.getLogger("rag_pipeline.api")
MODES: tuple[Mode, ...] = ("vector", "lexical", "hybrid")
_UPLOAD_OVERHEAD = 64 * 1024  # multipart framing around the file
_BUSY_WAIT_SECONDS = 5.0
_READY_PROBE_SECONDS = 2.0
ROUTE_TEMPLATES = (
    "/health",
    "/ready",
    "/metrics",
    "/api/v1/documents",
    "/api/v1/documents/{document_id}",
    "/api/v1/search",
    "/api/v1/query",
    "/api/v1/tasks/{task_id}",
    "/docs",
    "/openapi.json",
)
_bearer = HTTPBearer(auto_error=False, description="Static API token (RAG_API_AUTH_TOKEN)")


@dataclass
class ApiComponents:
    """Optional pre-built infrastructure. Anything supplied is *not* closed by the app."""

    embedder: EmbeddingProvider | None = None
    store: VectorStore | None = None
    generator: GenerationProvider | None = None


@dataclass
class AppState:
    """Everything the request handlers share; created by the lifespan, closed by it."""

    settings: Settings
    verifier: TokenVerifier
    service: IngestionService
    retrievers: dict[str, Retriever]
    pipelines: dict[str, RagPipeline]
    store: VectorStore
    tasks: TaskManager
    staging: Path
    incoming: Path
    upload_limit: int
    limiter: asyncio.Semaphore
    lockout: AuthLockout
    telemetry: Telemetry
    _locks: dict[str, tuple[asyncio.Lock, int]] = field(default_factory=dict)
    ready: bool = False

    @asynccontextmanager
    async def name_lock(self, name: str) -> AsyncIterator[None]:
        """Serialise work on one staged file name; the lock table never outgrows live users."""
        lock, users = self._locks.get(name, (asyncio.Lock(), 0))
        self._locks[name] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            lock, users = self._locks[name]
            if users <= 1:
                del self._locks[name]
            else:
                self._locks[name] = (lock, users - 1)

    @asynccontextmanager
    async def limited(self) -> AsyncIterator[None]:
        """Bound concurrent search/query work; excess callers wait briefly, then get 503."""
        try:
            await asyncio.wait_for(self.limiter.acquire(), _BUSY_WAIT_SECONDS)
        except TimeoutError:
            raise ApiError(
                503, "busy", "the server is busy; retry shortly", retryable=True,
                headers={"Retry-After": "1"},
            ) from None  # fmt: skip
        try:
            yield
        finally:
            self.limiter.release()


def _state(request: Request) -> AppState:
    state: AppState = request.app.state.rag
    return state


async def require_auth(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Reject requests without a valid bearer token (401, ``WWW-Authenticate: Bearer``)."""
    state = _state(request)
    peer = str(getattr(request.state, "peer", "unknown"))
    wait = state.lockout.retry_after(peer)
    if wait is not None:  # locked out: do not even evaluate the token
        state.telemetry.rejections.inc(reason="auth_lockout")
        raise ApiError(429, "locked_out", "too many failed attempts; try again later",
                       retryable=True,
                       headers={"Retry-After": str(max(1, int(wait + 0.999)))})  # fmt: skip
    presented = credentials.credentials if credentials else None
    if not state.verifier.verify(presented):
        state.lockout.failure(peer)
        raise ApiError(401, "unauthorized", "missing or invalid bearer token",
                       headers={"WWW-Authenticate": "Bearer"})  # fmt: skip
    state.lockout.success(peer)


# -- conversions: domain -> API models -----------------------------------------------------


def _refs(refs: tuple[SourceRef, ...]) -> list[SourceRefOut]:
    return [
        SourceRefOut(source_uri=r.source_uri, document_id=r.document_id, chunk_id=r.chunk_id)
        for r in refs
    ]


def _hit(result: RetrievalResult) -> SearchHit:
    chunk = result.chunk
    return SearchHit(
        rank=result.rank,
        score=result.score,
        score_kind=result.score_kind.value,
        retriever=result.retriever,
        source_uri=chunk.source_uri,
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        title=chunk.title,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        section=list(chunk.section),
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        text=chunk.text,
        components=[
            ComponentOut(
                retriever=c.retriever, rank=c.rank, score=c.score, score_kind=c.score_kind.value
            )
            for c in result.components
        ],
        also_found_in=_refs(result.also_found_in),
    )


def _citation(c: Citation) -> CitationOut:
    return CitationOut(
        label=c.label,
        source_uri=c.source_uri,
        document_id=c.document_id,
        chunk_id=c.chunk_id,
        title=c.title,
        page_start=c.page_start,
        page_end=c.page_end,
        section=list(c.section),
        start_char=c.start_char,
        end_char=c.end_char,
        excerpt=c.excerpt,
        also_found_in=_refs(c.also_found_in),
    )


def _evidence(item: EvidenceItem) -> EvidenceOut:
    return EvidenceOut(
        label=item.label,
        source_uri=item.source_uri,
        document_id=item.document_id,
        chunk_id=item.chunk_id,
        score=item.score,
        score_kind=item.score_kind.value,
        start_char=item.start_char,
        end_char=item.end_char,
        page_start=item.page_start,
        page_end=item.page_end,
        section=list(item.section),
        text=item.text,
    )


def _query_response(answer: RagAnswer, request_id: str) -> QueryResponse:
    usage = answer.usage
    return QueryResponse(
        request_id=request_id,
        status=answer.status.value,
        question=answer.question,
        answer=answer.answer,
        citations=[_citation(c) for c in answer.citations],
        evidence=[_evidence(e) for e in answer.evidence],
        decisions=[
            DecisionOut(
                source_uri=d.source_uri,
                chunk_id=d.chunk_id,
                rank=d.rank,
                score_kind=d.score_kind.value,
                score=d.score,
                accepted=d.accepted,
                reason=d.reason,
            )
            for d in answer.decisions[:20]
        ],
        generation=GenerationOut(
            invoked=answer.generation_invoked,
            model_id=answer.model_id,
            simulated=answer.simulated,
            truncated=answer.truncated,
            usage=(
                UsageOut(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                )
                if usage
                else None
            ),
        ),
        citation_check=answer.citation_check,
        entailment_verified=answer.entailment_verified,
        dropped_for_budget=answer.dropped_for_budget,
        violations=list(answer.violations),
    )


def _filters(items: list[FilterIn]) -> list[MetadataFilter]:
    try:
        return [MetadataFilter(field=f.field, value=f.value) for f in items]
    except ValidationError:
        raise ApiError(422, "invalid_request", "a filter value is not acceptable") from None


def _summarize(outcome: DocumentOutcome) -> TaskResult:
    return TaskResult(
        source_uri=outcome.source_uri,
        disposition=outcome.disposition.value,
        document_id=outcome.document_id,
        previous_document_id=outcome.previous_document_id,
        media_type=outcome.media_type,
        chunk_count=outcome.chunk_count,
        duplicate_of=outcome.duplicate_of,
        warnings=list(outcome.warnings),
    )


def _ingest_job(state: AppState, name: str, spooled: Path) -> Job:
    """The task body. Whatever happens, the spooled and staged files are removed."""

    async def job() -> TaskResult | PipelineError:
        staged = state.staging / name
        try:
            async with state.name_lock(name):
                await asyncio.to_thread(os.replace, spooled, staged)
                try:
                    began = time.perf_counter()
                    report = await state.service.ingest([name])
                    state.telemetry.ingestion_finished(
                        report.outcomes[0], time.perf_counter() - began
                    )
                    if report.outcomes[0].error is not None:
                        state.telemetry.db_failure(report.outcomes[0].error)
                finally:
                    remove_quietly(staged)
            outcome = report.outcomes[0]
            return outcome.error if outcome.error is not None else _summarize(outcome)
        finally:
            remove_quietly(spooled)
            remove_quietly(staged)

    return job


# -- application factory -------------------------------------------------------------------


def create_app(settings: Settings, *, components: ApiComponents | None = None) -> FastAPI:
    """Build the application. Raises ``PipelineException`` if no API token is configured."""
    if settings.api_auth_token is None:
        raise PipelineException.of(
            ErrorCode.CONFIGURATION,
            PipelineStage.CONFIG,
            "RAG_API_AUTH_TOKEN is required (at least 16 characters, e.g. `openssl rand -hex 24`)",
        )
    injected = components or ApiComponents()
    telemetry = Telemetry(routes=ROUTE_TEMPLATES)
    upload_limit = min(settings.api_max_upload_bytes, settings.max_document_bytes)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            app.state.rag = await _build_state(settings, injected, upload_limit, stack, telemetry)
            app.state.rag.ready = True
            logger.info("api ready")
            try:
                yield
            finally:
                app.state.rag.ready = False

    docs = settings.api_enable_docs
    app = FastAPI(
        title="rag-document-pipeline reference API",
        version="0.1.0",
        description="Single-tenant reference API. Not a multi-tenant service.",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.add_middleware(
        RequestContextMiddleware,
        default_limit=settings.api_max_request_bytes,
        path_limits={"/api/v1/documents": upload_limit + _UPLOAD_OVERHEAD},
        max_response_bytes=settings.api_max_response_bytes,
        max_in_flight=settings.api_max_in_flight,
        limiter=RateLimiter(
            rate_per_minute=settings.api_rate_limit_per_minute,
            burst=settings.api_rate_limit_burst,
            max_peers=settings.api_rate_limit_max_peers,
        ),
        trusted_proxy_hops=settings.api_trusted_proxy_hops,
        telemetry=telemetry,
    )
    app.state.telemetry = telemetry
    install_error_handlers(app)
    _register_routes(app, settings)
    return app


async def _build_state(
    settings: Settings,
    injected: ApiComponents,
    upload_limit: int,
    stack: AsyncExitStack,
    telemetry: Telemetry,
) -> AppState:
    assert settings.api_auth_token is not None  # noqa: S101 - checked by create_app
    raw_embedder = injected.embedder or build_embedder(
        settings,
        on_retry=lambda: telemetry.embedding_retries.inc(provider=settings.embedding_provider),
    )
    if injected.embedder is None:
        stack.push_async_callback(_aclose, raw_embedder)
    embedder: EmbeddingProvider = InstrumentedEmbeddingProvider(
        raw_embedder, telemetry, settings.embedding_provider
    )
    store = injected.store if injected.store is not None else await open_store(settings, embedder)
    if injected.store is None:
        stack.push_async_callback(_aclose, store)
    raw_generator = injected.generator or build_generator(
        settings,
        on_retry=lambda: telemetry.generation_retries.inc(provider=settings.generation_provider),
    )
    if injected.generator is None:
        stack.push_async_callback(_aclose, raw_generator)
    generator: GenerationProvider = InstrumentedGenerationProvider(
        raw_generator, telemetry, settings.generation_provider
    )

    staging = Path(tempfile.mkdtemp(prefix="rag-api-"))
    stack.callback(shutil.rmtree, staging, ignore_errors=True)
    incoming = staging / ".incoming"
    incoming.mkdir(mode=0o700)

    local = build_local_pipeline(
        settings.model_copy(update={"max_document_bytes": upload_limit}),
        staging,
        embedder=embedder,
        store=store,
    )
    restored = await local.service.restore()
    logger.info("restored %d indexed source(s)", restored)

    tasks = TaskManager(
        queue_size=settings.api_ingest_queue_size,
        workers=settings.api_ingest_workers,
        job_timeout_seconds=settings.api_ingest_timeout_seconds,
        retention=settings.api_task_retention,
    )
    tasks.start()

    async def stop_tasks() -> None:
        await tasks.shutdown(settings.api_shutdown_grace_seconds)

    stack.push_async_callback(stop_tasks)
    state = AppState(
        settings=settings,
        verifier=TokenVerifier(settings.api_auth_token),
        service=local.service,
        retrievers={m: build_retriever(settings, embedder, store, mode=m) for m in MODES},
        pipelines={
            m: build_rag_pipeline(
                settings, embedder, store, generator, mode=m, observer=telemetry.for_mode(m)
            )
            for m in MODES
        },
        store=store,
        tasks=tasks,
        staging=staging,
        incoming=incoming,
        upload_limit=upload_limit,
        limiter=asyncio.Semaphore(settings.api_max_concurrent_queries),
        lockout=AuthLockout(
            max_failures=settings.api_auth_max_failures,
            window_seconds=settings.api_auth_failure_window_seconds,
            lockout_seconds=settings.api_auth_lockout_seconds,
            max_peers=settings.api_rate_limit_max_peers,
        ),
        telemetry=telemetry,
    )
    telemetry.bind_tasks(lambda: tasks.queue_depth, lambda: tasks.active)
    return state


async def _aclose(resource: object) -> None:
    """Close a component through ``close`` or ``aclose`` if it has either."""
    for name in ("close", "aclose"):
        closer = getattr(resource, name, None)
        if closer is not None:
            await closer()
            return


def _register_routes(app: FastAPI, settings: Settings) -> None:  # noqa: PLR0915 - route table
    protected = [Depends(require_auth)]
    docs = settings.api_enable_docs
    errors: dict[int | str, dict[str, Any]] = {
        code: {"model": ErrorResponse} for code in (401, 404, 413, 415, 422, 500, 502, 503, 504)
    }

    @app.get("/health", include_in_schema=docs)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", include_in_schema=docs)
    async def ready(request: Request, response: Response) -> dict[str, str]:
        state: AppState | None = getattr(request.app.state, "rag", None)
        try:
            if state is None or not state.ready or not state.tasks.running:
                raise ApiError(503, "not_ready", "not ready")
            await asyncio.wait_for(state.store.count(), _READY_PROBE_SECONDS)
        except (ApiError, TimeoutError, PipelineException, OSError):
            response.status_code = 503
            return {"status": "not_ready"}
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False, dependencies=protected)
    async def metrics(request: Request) -> Response:
        if not settings.api_metrics_enabled:
            raise ApiError(404, "not_found", "not found")
        body = _state(request).telemetry.registry.render()
        return Response(body, media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post(
        "/api/v1/documents",
        status_code=202,
        response_model=UploadAccepted,
        dependencies=protected,
        responses=errors,
        tags=["documents"],
        summary="Upload a document for ingestion",
    )
    async def upload_document(
        request: Request,
        file: Annotated[UploadFile, File(description="PDF, DOCX, Markdown or text")],
    ) -> UploadAccepted:
        state = _state(request)
        name = safe_upload_name(file.filename)
        try:
            spooled = await spool_upload(file, state.incoming, state.upload_limit)
        except PipelineException as exc:
            if exc.error.code is ErrorCode.LIMIT_EXCEEDED:
                raise ApiError(413, "request_too_large", exc.error.message) from None
            raise
        try:
            task_id = state.tasks.submit(_ingest_job(state, name, spooled))
        except QueueFullError:
            remove_quietly(spooled)
            raise ApiError(503, "queue_full", "the ingestion queue is full; retry later",
                           retryable=True, headers={"Retry-After": "5"}) from None  # fmt: skip
        except ShuttingDownError:
            remove_quietly(spooled)
            raise ApiError(503, "shutting_down", "the server is shutting down",
                           retryable=True) from None  # fmt: skip
        return UploadAccepted(
            request_id=request_id_of(request),
            task_id=task_id,
            filename=name,
            status_url=f"/api/v1/tasks/{task_id}",
        )

    @app.get("/api/v1/documents", response_model=DocumentPage, dependencies=protected,
             responses=errors, tags=["documents"], summary="List indexed documents")  # fmt: skip
    async def list_documents(
        request: Request,
        limit: Annotated[int, Query(ge=1)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> DocumentPage:
        state = _state(request)
        limit = min(limit, state.settings.api_max_page_size)
        entries = state.service.registry.entries()
        return DocumentPage(
            items=[_summary(e) for e in entries[offset : offset + limit]],
            total=len(entries),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/documents/{document_id}", response_model=DocumentSummary,
             dependencies=protected, responses=errors, tags=["documents"],
             summary="Get one indexed document")  # fmt: skip
    async def get_document(
        request: Request, document_id: Annotated[DocumentIdPath, PathParam()]
    ) -> DocumentSummary:
        for entry in _state(request).service.registry.entries():
            if entry.document_id == document_id:
                return _summary(entry)
        raise ApiError(404, "not_found", "no such document")

    @app.delete("/api/v1/documents/{document_id}", status_code=204, dependencies=protected,
                responses=errors, tags=["documents"],
                summary="Delete a document's source (all revisions) from the index")  # fmt: skip
    async def delete_document(
        request: Request, document_id: Annotated[DocumentIdPath, PathParam()]
    ) -> Response:
        state = _state(request)
        for entry in state.service.registry.entries():
            if entry.document_id == document_id:
                await state.service.remove(entry.source_uri)
                return Response(status_code=204)
        raise ApiError(404, "not_found", "no such document")

    @app.post("/api/v1/search", response_model=SearchResponse, dependencies=protected,
              responses=errors, tags=["retrieval"], summary="Retrieve ranked chunks")  # fmt: skip
    async def search(request: Request, body: SearchRequest) -> SearchResponse:
        state = _state(request)
        mode: Mode = body.mode or state.settings.retrieval_mode
        query = RetrievalQuery(
            text=body.query.strip() or " ",
            top_k=body.top_k or state.settings.default_top_k,
            min_score=-1.0,
            filters=tuple(_filters(body.filters)),
        )
        async with state.limited():
            results = await with_timeout(
                state.retrievers[mode].retrieve(query),
                seconds=state.settings.operation_timeout_seconds,
                stage=PipelineStage.RETRIEVE,
            )
        return SearchResponse(
            request_id=request_id_of(request), mode=mode, results=[_hit(r) for r in results]
        )

    @app.post("/api/v1/query", response_model=QueryResponse, dependencies=protected,
              responses=errors, tags=["retrieval"],
              summary="Answer a question from the indexed documents")  # fmt: skip
    async def query(request: Request, response: Response, body: QueryRequest) -> QueryResponse:
        state = _state(request)
        mode: Mode = body.mode or state.settings.retrieval_mode
        async with state.limited():
            answer = await with_timeout(
                state.pipelines[mode].ask(
                    body.question, top_k=body.top_k, filters=_filters(body.filters)
                ),
                seconds=state.settings.rag_deadline_seconds + 5,
                stage=PipelineStage.GENERATE,
            )
        request_id = request_id_of(request)
        if answer.status is TerminationReason.PROVIDER_FAILURE and answer.error is not None:
            # An unexpected failure inside the provider is still upstream: 502, not 500.
            status = (
                502
                if answer.error.code is ErrorCode.INTERNAL
                else status_for(PipelineException(answer.error))
            )
            raise ApiError(status, "provider_failure", "the generation provider failed",
                           retryable=answer.error.retryable)  # fmt: skip
        if answer.status is TerminationReason.GENERATION_REJECTED:
            raise ApiError(502, "generation_rejected",
                           "the model's answer failed validation and was withheld")  # fmt: skip
        return _query_response(answer, request_id)

    @app.get("/api/v1/tasks/{task_id}", response_model=TaskView, dependencies=protected,
             responses=errors, tags=["tasks"], summary="Ingestion task status")  # fmt: skip
    async def get_task(request: Request, task_id: Annotated[TaskIdPath, PathParam()]) -> TaskView:
        view = _state(request).tasks.get(task_id)
        if view is None:
            raise ApiError(404, "not_found", "no such task")
        return view


def _summary(entry: object) -> DocumentSummary:
    from rag_pipeline.storage import IndexedSource  # noqa: PLC0415

    assert isinstance(entry, IndexedSource)  # noqa: S101
    return DocumentSummary(
        document_id=entry.document_id,
        source_uri=entry.source_uri,
        content_hash=entry.content_hash,
        source_hash=entry.source_hash,
        chunk_count=len(entry.chunk_ids),
        fingerprint=entry.fingerprint,
    )
