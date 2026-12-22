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
from rag_pipeline.infrastructure.config import load_settings
from rag_pipeline.infrastructure.local import LocalPipeline, build_local_pipeline
from rag_pipeline.ingestion.report import Disposition, DocumentOutcome, IngestionReport

BANNER = (
    "LOCAL DOCUMENT INGESTION (offline). Parsing, normalisation and chunking are real.\n"
    "Embeddings, retrieval scores and the answer below are SIMULATED: hashed word counts and\n"
    "extracted text, with no network, API keys, database or language model."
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


def render_report(report: IngestionReport, *, strategy: str, size: int, overlap: int) -> str:
    """Format a report: provenance and parsing first, then chunks, then the summary."""
    lines = [
        BANNER,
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


async def _simulated_downstream(pipeline: LocalPipeline, question: str, top_k: int) -> list[str]:
    results = await pipeline.retriever.retrieve(RetrievalQuery(text=question, top_k=top_k))
    response = await pipeline.generator.generate(
        GenerationRequest(query=question, contexts=results)
    )
    lines = ["", "== Simulated downstream (hashing embedder + extractive answer) ==",
             f"Question: {question}"]  # fmt: skip
    for result in results:
        chunk = result.chunk
        lines.append(
            f"  {result.rank}. score={result.score:.3f} {chunk.source_uri} "
            f"[{chunk.start_char}:{chunk.end_char}]"
        )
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
    parser.add_argument("--query", help="also run a simulated retrieval + answer")
    parser.add_argument("--report-json", type=Path, help="write the report as JSON (no overwrite)")
    parser.add_argument("--overwrite", action="store_true", help="allow --report-json to overwrite")
    return parser


async def _run(args: argparse.Namespace) -> tuple[str, int]:
    overrides = {
        key: value
        for key, value in {
            "chunk_strategy": args.strategy,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "max_chunks_per_document": args.max_chunks,
        }.items()
        if value is not None
    }
    settings = load_settings(**overrides)
    root, target = _root_and_target(args.path)
    pipeline = build_local_pipeline(settings, root, preview_chunks=max(args.show_chunks, 0))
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
    )
    if discovery.skipped_total:
        shown = ", ".join(f"{s.path}: {s.reason}" for s in discovery.skipped[:_MAX_SKIPPED_SHOWN])
        more = ", …" if discovery.skipped_total > _MAX_SKIPPED_SHOWN else ""
        text += f"\n  skipped={discovery.skipped_total} ({shown}{more})"
    if args.query and report.total_chunks:
        text += "\n".join(
            ["", *await _simulated_downstream(pipeline, args.query, settings.default_top_k)]
        )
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
