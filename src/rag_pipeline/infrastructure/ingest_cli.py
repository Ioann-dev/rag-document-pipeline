"""Offline CLI: ingest a local file or directory and print a bounded, labelled report."""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_pipeline.domain import (
    GenerationRequest,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
)
from rag_pipeline.execution import with_timeout
from rag_pipeline.infrastructure.config import Settings, load_settings
from rag_pipeline.infrastructure.local import LocalPipeline, build_local_pipeline
from rag_pipeline.infrastructure.wiring import build_embedder, open_store
from rag_pipeline.ingestion.report import Disposition, DocumentOutcome, IngestionReport

BANNER = (
    "LOCAL DOCUMENT INGESTION (offline). Parsing, normalisation and chunking are real.\n"
    "Embeddings, retrieval scores and the answer below are SIMULATED: hashed word counts and\n"
    "extracted text, with no network, API keys, database or language model."
)


def banner_for(settings: Settings) -> str:
    """Truthful header: says what is real and what is simulated for this configuration."""
    if settings.embedding_provider == "openai":
        head = "LOCAL DOCUMENT INGESTION (network enabled: embeddings come from OpenAI)."
        embeddings = "Embeddings are REAL semantic vectors; the final answer is still SIMULATED."
    else:
        head = "LOCAL DOCUMENT INGESTION (offline)."
        embeddings = "Embeddings are SIMULATED (hashed word counts: lexical, not semantic)."
    store = (
        "Chunks are stored in PostgreSQL/pgvector."
        if settings.store_backend == "postgres"
        else "Chunks are stored in memory."
    )
    return (
        f"{head} Parsing, normalisation and chunking are real.\n"
        f"{embeddings} The answer below is extracted text, not a language model.\n{store}"
    )


_MAX_SHOWN_CHARS = 12
_EXIT_PARTIAL = 2
_MAX_SKIPPED_SHOWN = 10


def _short(digest: str | None) -> str:
    return f"{digest[:_MAX_SHOWN_CHARS]}…" if digest else "-"


def render_outcome(outcome: DocumentOutcome) -> list[str]:
    """Provenance, parsed/normalised facts and diagnostics for one document."""
    lines = [f"[{outcome.disposition.value}] {outcome.source_uri or outcome.location}"]
    if outcome.media_type:
        lines.append(f"    media type:        {outcome.media_type}")
    lines.append(
        f"    original source:   {outcome.source_bytes} bytes, "
        f"raw-bytes sha256 {_short(outcome.source_hash)}"
    )
    lines.append(
        f"    canonical text:    {outcome.content_chars} chars, "
        f"text sha256 {_short(outcome.content_hash)} (offsets refer to this text)"
    )
    if outcome.document_id:
        lines.append(f"    document_id:       {outcome.document_id}")
    if outcome.previous_document_id:
        lines.append(f"    replaced version:  {outcome.previous_document_id}")
    if outcome.disposition is not Disposition.FAILED:
        lines.append(
            f"    chunks:            {outcome.chunk_count} indexed"
            f" ({outcome.chunks_not_indexed} without word characters not indexed)"
        )
    if outcome.duplicate_of:
        lines.append(
            f"    duplicate of:      {outcome.duplicate_of} ({outcome.duplicate_match})"
            " - both sources kept"
        )
    lines += [f"    warning:           {warning}" for warning in outcome.warnings]
    if outcome.error:
        error = outcome.error
        lines.append(f"    ERROR:             [{error.stage}/{error.code}] {error.message}")
    return lines


def render_report(
    report: IngestionReport, *, strategy: str, size: int, overlap: int, banner: str = BANNER
) -> str:
    """Format a report: provenance and parsing first, then chunks, then the summary."""
    lines = [
        banner,
        "",
        f"normalization v{report.normalization_version}; chunking {strategy} "
        f"(size={size}, overlap={overlap}; offsets are canonical-text characters)",
        "",
        "== Source provenance, parsing and normalisation ==",
    ]
    for outcome in report.outcomes:
        lines += render_outcome(outcome)
    previews = [o for o in report.outcomes if o.chunk_previews]
    if previews:
        lines += ["", "== Chunks (bounded preview, whitespace-normalised) =="]
        for outcome in previews:
            lines.append(outcome.source_uri or outcome.location)
            for chunk in outcome.chunk_previews:
                page = f" p{chunk.page_start}-{chunk.page_end}" if chunk.page_start else ""
                section = f" § {' > '.join(chunk.section)}" if chunk.section else ""
                lines.append(
                    f"    #{chunk.index} [{chunk.start_char}:{chunk.end_char}]{page}{section}"
                    f"  {chunk.preview!r}"
                )
    summary = report.summary()
    lines += ["", "== Summary ==", "  " + " ".join(f"{k}={v}" for k, v in summary.items())]
    return "\n".join(lines)


async def _simulated_downstream(
    pipeline: LocalPipeline, settings: Settings, question: str
) -> list[str]:
    results = await pipeline.retriever.retrieve(
        RetrievalQuery(text=question, top_k=settings.default_top_k)
    )
    default_stack = (
        settings.embedding_provider == "hashing"
        and settings.store_backend == "memory"
        and settings.retrieval_mode == "vector"
        and not settings.rerank
        and not settings.collapse_duplicates
    )
    extras = [
        name
        for name, on in (("rerank", settings.rerank), ("dedup", settings.collapse_duplicates))
        if on
    ]
    header = (
        "== Simulated downstream (hashing embedder + extractive answer) =="
        if default_stack
        else f"== Retrieval ({settings.retrieval_mode}{''.join(', ' + e for e in extras)}; "
        f"{settings.embedding_provider} embeddings, {settings.store_backend} store) "
        "+ simulated extractive answer =="
    )
    response = await pipeline.generator.generate(
        GenerationRequest(query=question, contexts=results)
    )
    lines = ["", header, f"Question: {question}"]
    for result in results:
        chunk = result.chunk
        lines.append(
            f"  {result.rank}. {result.score_kind.value}={result.score:.4f} {chunk.source_uri} "
            f"[{chunk.start_char}:{chunk.end_char}] via {result.retriever}"
        )
        lines += [
            f"       from {part.retriever}: rank {part.rank}, "
            f"{part.score_kind.value}={part.score:.4f}"
            for part in result.components
        ]
        lines += [f"       also found in {ref.source_uri}" for ref in result.also_found_in]
    lines += [f"Answer (simulated={response.simulated}):", f"  {response.text}"]
    return lines


def _root_and_target(path: Path) -> tuple[Path, str]:
    resolved = path.resolve(strict=True)
    if resolved.is_dir():
        return resolved, "."
    return resolved.parent, resolved.name


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for ``rag-pipeline-ingest``."""
    parser = argparse.ArgumentParser(
        prog="rag-pipeline-ingest",
        description="Ingest a local file or directory offline and print a bounded report.",
    )
    parser.add_argument("path", type=Path, help="file or directory to ingest")
    parser.add_argument("--recursive", action="store_true", help="descend into subdirectories")
    parser.add_argument("--strategy", choices=["fixed", "paragraph", "sentence", "heading"])
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--max-chunks", type=int, help="per-document chunk limit")
    parser.add_argument("--show-chunks", type=int, default=3, help="chunk previews per document")
    parser.add_argument("--query", help="also run retrieval and a simulated extractive answer")
    parser.add_argument("--store", choices=["memory", "postgres"], help="index backend")
    parser.add_argument("--mode", choices=["vector", "lexical", "hybrid"], help="retrieval mode")
    parser.add_argument("--rerank", action="store_true", help="apply the heuristic reranker")
    parser.add_argument(
        "--collapse-duplicates", action="store_true", help="collapse identical chunk text"
    )
    parser.add_argument("--report-json", type=Path, help="write the report as JSON (no overwrite)")
    parser.add_argument("--overwrite", action="store_true", help="allow --report-json to overwrite")
    return parser


async def _close(resource: object) -> None:
    """Close a store/embedder if it offers ``close`` or ``aclose``."""
    for name in ("close", "aclose"):
        closer = getattr(resource, name, None)
        if closer is not None:
            await closer()
            return


async def _ingest_and_render(
    pipeline: LocalPipeline, settings: Settings, target: str, args: argparse.Namespace
) -> tuple[str, IngestionReport]:
    discovery = await pipeline.loader.discover(target, recursive=args.recursive)
    report = await with_timeout(
        pipeline.service.ingest(discovery.locations),
        seconds=settings.operation_timeout_seconds * max(len(discovery.locations), 1),
        stage=PipelineStage.PIPELINE,
    )
    text = render_report(
        report,
        strategy=settings.chunk_strategy,
        size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        banner=banner_for(settings),
    )
    if discovery.skipped_total:
        shown = ", ".join(f"{s.path}: {s.reason}" for s in discovery.skipped[:_MAX_SKIPPED_SHOWN])
        more = ", …" if discovery.skipped_total > _MAX_SKIPPED_SHOWN else ""
        text += f"\n  skipped={discovery.skipped_total} ({shown}{more})"
    if args.query and report.total_chunks:
        text += "\n".join(["", *await _simulated_downstream(pipeline, settings, args.query)])
    return text, report


async def _run(args: argparse.Namespace) -> tuple[str, int]:
    overrides = {
        key: value
        for key, value in {
            "chunk_strategy": args.strategy,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "max_chunks_per_document": args.max_chunks,
            "store_backend": args.store,
            "retrieval_mode": args.mode,
            "rerank": True if args.rerank else None,
            "collapse_duplicates": True if args.collapse_duplicates else None,
        }.items()
        if value is not None
    }
    settings = load_settings(**overrides)
    root, target = _root_and_target(args.path)
    embedder = build_embedder(settings)
    store = await open_store(settings, embedder)
    try:
        pipeline = build_local_pipeline(
            settings, root, preview_chunks=max(args.show_chunks, 0), embedder=embedder, store=store
        )
        await pipeline.service.restore()
        text, report = await _ingest_and_render(pipeline, settings, target, args)
    finally:
        await _close(store)
        await _close(embedder)
    if args.report_json:
        _write_json(args.report_json, report, overwrite=args.overwrite)
    return text, (_EXIT_PARTIAL if report.count(Disposition.FAILED) else 0)


def _write_json(path: Path, report: IngestionReport, *, overwrite: bool) -> None:
    payload = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    except FileExistsError:
        msg = f"{path.name} already exists; pass --overwrite to replace it"
        raise SystemExit(msg) from None


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point. Exit codes: 0 ok, 2 some documents failed, 1 fatal error."""
    args = build_parser().parse_args(argv)
    try:
        text, code = asyncio.run(_run(args))
    except PipelineException as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"error: path not found: {args.path.name}", file=sys.stderr)
        return 1
    print(text)
    return code
