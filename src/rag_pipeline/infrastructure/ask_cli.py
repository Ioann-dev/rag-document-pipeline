"""``rag-pipeline-ask``: ingest local documents and answer a question with validated citations."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_pipeline.domain import PipelineException
from rag_pipeline.infrastructure.config import Settings, load_settings
from rag_pipeline.infrastructure.local import build_local_pipeline
from rag_pipeline.infrastructure.wiring import (
    build_embedder,
    build_generator,
    build_rag_pipeline,
    open_store,
)
from rag_pipeline.rag import RagAnswer, TerminationReason

_EXIT_NO_ANSWER = 3

_MEANING = {
    TerminationReason.ANSWERED: "answered from validated evidence",
    TerminationReason.NO_RESULTS: "no results: retrieval found nothing; no generation call made",
    TerminationReason.INSUFFICIENT_EVIDENCE: (
        "INSUFFICIENT EVIDENCE: results existed but none passed the evidence policy; "
        "no generation call was made"
    ),
    TerminationReason.CONTEXT_BUDGET_EXHAUSTED: (
        "context budget exhausted: accepted evidence did not fit; no generation call was made"
    ),
    TerminationReason.MODEL_DECLINED: "the model declined: it judged the sources insufficient",
    TerminationReason.GENERATION_REJECTED: (
        "generation rejected: the model output failed validation and was withheld"
    ),
    TerminationReason.PROVIDER_FAILURE: "provider failure: the generation call failed",
}


def banner(settings: Settings) -> str:
    """A header that says exactly what is real and what is simulated."""
    simulated = settings.generation_provider == "extractive"
    gen = (
        "The ANSWER is SIMULATED: the offline extractive provider quotes retrieved text; "
        "no language model is called."
        if simulated
        else f"The answer comes from a LIVE {settings.generation_provider} model."
    )
    emb = (
        "Embeddings are lexical hashed word counts (not semantic)."
        if settings.embedding_provider == "hashing"
        else "Embeddings are REAL semantic vectors from OpenAI."
    )
    real = "Parsing, chunking, evidence gating and citation checks are real."
    return f"RAG QUESTION ANSWERING. {real}\n{emb} {gen}"


def render(answer: RagAnswer, settings: Settings, *, show_decisions: bool) -> str:
    """Human-readable result with evidence, citations and the evidence policy's reasons."""
    lines = [
        banner(settings),
        "",
        f"Question: {answer.question}",
        f"Outcome:  {_MEANING[answer.status]}",
    ]
    if answer.status is TerminationReason.ANSWERED:
        lines += [
            "",
            f"Answer (simulated={answer.simulated}):",
            f"  {answer.answer}",
            "",
            "Citations (structurally validated):",
        ]
        for c in answer.citations:
            page = f" p{c.page_start}-{c.page_end}" if c.page_start else ""
            where = f" § {' > '.join(c.section)}" if c.section else ""
            lines.append(
                f"  [{c.label}] {c.source_uri}{page}{where} chars {c.start_char}:{c.end_char}"
            )
            lines.append(f'      "{c.excerpt}"')
            lines += [f"      also found in {r.source_uri}" for r in c.also_found_in]
        lines.append(
            "  note: citations are verified to point at the evidence supplied; "
            "they do NOT prove the cited text supports the answer."
        )
    if answer.error:
        lines.append(f"Error: [{answer.error.stage}/{answer.error.code}] {answer.error.message}")
    lines += [f"Violation: {v}" for v in answer.violations]
    lines.append(
        f"Generation called: {answer.generation_invoked}"
        + (
            f"; tokens in/out {answer.usage.input_tokens}/{answer.usage.output_tokens}"
            if answer.usage
            else ""
        )
    )
    if show_decisions and answer.decisions:
        lines += ["", "Evidence decisions (rank, accepted, why):"]
        for d in answer.decisions:
            verdict = "ACCEPT" if d.accepted else "reject"
            score = f"[{d.score_kind.value} {d.score:.3f}]"
            lines.append(f"  {d.rank}. {verdict} {d.source_uri}  {score} {d.reason}")
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> tuple[str, int]:
    overrides = {
        k: v
        for k, v in {
            "chunk_strategy": args.strategy,
            "retrieval_mode": args.mode,
            "rerank": True if args.rerank else None,
            "collapse_duplicates": True if args.collapse_duplicates else None,
            "store_backend": args.store,
        }.items()
        if v is not None
    }
    settings = load_settings(**overrides)
    path = args.path.resolve(strict=True)
    root, target = (path, ".") if path.is_dir() else (path.parent, path.name)
    embedder = build_embedder(settings)
    store = await open_store(settings, embedder)
    generator = build_generator(settings)
    try:
        pipe = build_local_pipeline(settings, root, embedder=embedder, store=store)
        await pipe.service.restore()
        found = await pipe.loader.discover(target, recursive=args.recursive)
        report = await pipe.service.ingest(found.locations)
        rag = build_rag_pipeline(settings, embedder, store, generator)
        answer = await rag.ask(args.question)
        text = render(answer, settings, show_decisions=args.show_decisions)
        failed = report.summary()["failed"]
        if failed:
            text += (
                f"\n({failed} document(s) failed to ingest; run rag-pipeline-ingest for details)"
            )
    finally:
        for resource in (generator, store, embedder):
            for name in ("close", "aclose"):
                closer = getattr(resource, name, None)
                if closer is not None:
                    await closer()
                    break
    return text, 0 if answer.status is TerminationReason.ANSWERED else _EXIT_NO_ANSWER


def main(argv: Sequence[str] | None = None) -> int:
    """Exit codes: 0 answered, 3 a valid outcome without an answer, 1 error."""
    parser = argparse.ArgumentParser(prog="rag-pipeline-ask", description=__doc__)
    parser.add_argument("path", type=Path, help="file or directory to ingest")
    parser.add_argument("question")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--strategy", choices=["fixed", "paragraph", "sentence", "heading"])
    parser.add_argument("--mode", choices=["vector", "lexical", "hybrid"])
    parser.add_argument("--store", choices=["memory", "postgres"])
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--collapse-duplicates", action="store_true")
    parser.add_argument(
        "--show-decisions", action="store_true", help="show the evidence policy's reasons"
    )
    args = parser.parse_args(argv)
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
