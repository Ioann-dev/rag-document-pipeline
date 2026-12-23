"""Reproducible local benchmarks for the rag-document-pipeline (not part of the package).

    uv run python benchmarks/run_benchmarks.py --scale small --out-dir bench-out
    RAG_BENCH_POSTGRES_DSN=postgresql://... uv run python benchmarks/run_benchmarks.py

What this measures: the cost of the *offline* pipeline stages and of the HTTP layer on this
machine, with synthetic data generated from a fixed seed. What it does NOT measure: real LLM or
embedding-API latency, accuracy, or anything about production load. The generator is the
simulated extractive provider and embeddings are lexical hashes. Numbers depend on the machine;
compare runs only on the same machine. No timing threshold is enforced anywhere.
"""

import argparse
import asyncio
import json
import os
import platform
import random
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from rag_pipeline.api import ApiComponents, create_app
from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import Document, DocumentSource, RetrievalQuery, SourceKind
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.generation import ExtractiveGenerationProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.wiring import build_rag_pipeline, build_retriever, open_store
from rag_pipeline.ingestion import IngestionLimits, IngestionService, InMemoryDocumentLoader
from rag_pipeline.processing import PlainTextParser, normalize_text
from rag_pipeline.storage import DocumentIndex, VectorStore

SCALES = {  # documents, kilobytes per document, queries, repetitions of timed micro-steps
    "small": {"docs": 40, "kb": 8, "queries": 60, "reps": 5, "api_requests": 120},
    "medium": {"docs": 200, "kb": 12, "queries": 200, "reps": 7, "api_requests": 400},
}
SEED = 20260101
SYLLABLES = ("ka", "lo", "mi", "ren", "tu", "sa", "vi", "on", "del", "pra", "qui", "zo", "ar", "be")
TOKEN = "benchmark-token-" + "0" * 16


def vocabulary(rng: random.Random, size: int = 1500) -> list[str]:
    """Deterministic pseudo-words (Zipf-like use gives realistic term frequency skew)."""
    words = {"".join(rng.choices(SYLLABLES, k=rng.randint(2, 4))) for _ in range(size * 2)}
    return sorted(words)[:size]


FUNCTION_WORDS = ("the", "of", "and", "in", "to", "is", "a", "for", "with", "that")


def with_function_words(rng: random.Random, content: list[str]) -> str:
    """Interleave common function words so the text looks like prose, not a keyword list."""
    out: list[str] = []
    for word in content:
        if rng.random() < 0.6:
            out.append(rng.choice(FUNCTION_WORDS))
        out.append(word)
    return " ".join(out).capitalize()


def make_corpus(docs: int, kb: int, rng: random.Random, words: list[str]) -> dict[str, str]:
    """``docs`` synthetic documents of about ``kb`` kilobytes each, with blank-line paragraphs."""
    weights = [1.0 / (rank + 1) for rank in range(len(words))]
    corpus: dict[str, str] = {}
    for index in range(docs):
        paragraphs: list[str] = []
        size = 0
        while size < kb * 1024:
            sentences = [
                with_function_words(rng, rng.choices(words, weights, k=rng.randint(8, 16))) + "."
                for _ in range(rng.randint(2, 4))
            ]
            paragraph = " ".join(sentences)
            paragraphs.append(paragraph)
            size += len(paragraph) + 2
        corpus[f"doc{index:04d}.txt"] = "\n\n".join(paragraphs)
    return corpus


def make_queries(
    corpus: dict[str, str], words: list[str], rng: random.Random, count: int
) -> list[str]:
    """Half the queries quote words from a real sentence (answerable), half are random words."""
    names = sorted(corpus)
    queries: list[str] = []
    for index in range(count):
        if index % 2 == 0:
            sentence = rng.choice(corpus[rng.choice(names)].split(".")).split()
            start = rng.randrange(max(1, len(sentence) - 5))
            queries.append(" ".join(sentence[start : start + 5]).lower() or "none")
        else:
            queries.append(" ".join(rng.choices(words[:200], k=4)))
    return queries


def stats(samples_s: Sequence[float]) -> dict[str, float]:
    """Median, p95 and mean in milliseconds, plus the sample count."""
    ordered = sorted(samples_s)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {
        "n": len(ordered),
        "median_ms": round(statistics.median(ordered) * 1000, 3),
        "p95_ms": round(p95 * 1000, 3),
        "mean_ms": round(statistics.fmean(ordered) * 1000, 3),
    }


def open_fds() -> int | None:
    """Number of open file descriptors of this process (None if the platform hides it)."""
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(directory))
        except OSError:
            continue
    return None


def environment() -> dict[str, Any]:
    """Execution environment (no hostnames, user names or paths)."""
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memory = 0
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gib": round(memory / 2**30, 1) if memory else None,
    }


async def timed(fn: Callable[[], Awaitable[object]], repeat: int) -> list[float]:
    """Run ``fn`` ``repeat`` times, returning each wall-clock duration in seconds."""
    out: list[float] = []
    for _ in range(repeat):
        began = time.perf_counter()
        await fn()
        out.append(time.perf_counter() - began)
    return out


async def index_corpus(
    corpus: dict[str, str], embedder: HashingEmbeddingProvider, store: VectorStore
) -> tuple[float, int]:
    """Ingest the corpus; returns (seconds, chunks)."""
    service = IngestionService(
        loader=InMemoryDocumentLoader(corpus, max_bytes=2_000_000),
        parser=PlainTextParser(),
        chunker=ParagraphChunker(max_chars=500, overlap_chars=50),
        embedder=embedder,
        store=store,
        limits=IngestionLimits(max_concurrency=4, embedding_batch_size=64),
        chunker_fingerprint="bench-paragraph-500",
    )
    began = time.perf_counter()
    report = await service.ingest(sorted(corpus))
    return time.perf_counter() - began, report.total_chunks


async def bench_stages(corpus: dict[str, str], reps: int) -> dict[str, Any]:
    """Normalisation, chunking and batched embeddings (no store involved)."""
    texts = list(corpus.values())
    total_mb = sum(len(t) for t in texts) / 1e6
    normalised = [normalize_text(t).text for t in texts]
    chunker = ParagraphChunker(max_chars=500, overlap_chars=50)
    embedder = HashingEmbeddingProvider(dimensions=256, max_batch_size=64)
    out: dict[str, Any] = {}

    async def norm() -> None:
        for text in texts:
            normalize_text(text)

    samples = await timed(norm, reps)
    out["normalize"] = stats(samples) | {
        "mb_per_s": round(total_mb / statistics.median(samples), 2)
    }

    docs = [
        Document.create(
            source=DocumentSource(
                uri=f"memory://{n}", kind=SourceKind.MEMORY, loader="bench", media_type="text/plain"
            ),
            content=c,
        )
        for n, c in zip(sorted(corpus), normalised, strict=True)
    ]

    async def chunk() -> None:
        for document in docs:
            chunker.chunk(document)

    samples = await timed(chunk, reps)
    chunks = [c for d in docs for c in chunker.chunk(d)]
    out["chunk"] = stats(samples) | {
        "chunks": len(chunks),
        "chunks_per_s": round(len(chunks) / statistics.median(samples)),
    }
    batch = [c.text for c in chunks[:512]]

    async def embed() -> None:
        for start in range(0, len(batch), 64):  # the provider caps a batch at 64 texts
            await embedder.embed(batch[start : start + 64])

    samples = await timed(embed, reps)
    out["embed_512_texts"] = stats(samples) | {
        "texts_per_s": round(len(batch) / statistics.median(samples))
    }
    return out


async def bench_retrieval(
    label: str, settings: Settings, store: VectorStore, queries: list[str], reps: int
) -> dict[str, Any]:
    """Per-query latency of each retrieval mode and of the end-to-end simulated RAG request."""
    embedder = HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    out: dict[str, Any] = {"store": label}
    for mode in ("lexical", "vector", "hybrid"):
        retriever = build_retriever(settings, embedder, store, mode=mode)
        samples: list[float] = []
        for _ in range(reps):
            for text in queries:
                began = time.perf_counter()
                await retriever.retrieve(RetrievalQuery(text=text, top_k=5, min_score=-1.0))
                samples.append(time.perf_counter() - began)
        out[mode] = stats(samples) | {"qps": round(1 / statistics.fmean(samples), 1)}
    pipeline = build_rag_pipeline(
        settings, embedder, store, ExtractiveGenerationProvider(), mode="hybrid"
    )
    samples = []
    outcomes: dict[str, int] = {}
    for text in queries:
        began = time.perf_counter()
        answer = await pipeline.ask(text)
        samples.append(time.perf_counter() - began)
        outcomes[answer.status.value] = outcomes.get(answer.status.value, 0) + 1
    out["rag_end_to_end_simulated"] = stats(samples) | {"outcomes": dict(sorted(outcomes.items()))}
    return out


async def wait_for_task(client: httpx.AsyncClient, auth: dict[str, str], task_id: str) -> None:
    """Poll a task until it is final (bounded: gives up after 30 s)."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        view = (await client.get(f"/api/v1/tasks/{task_id}", headers=auth)).json()
        if view["status"] in ("succeeded", "failed", "cancelled"):
            return
        await asyncio.sleep(0.01)


async def bench_api(corpus: dict[str, str], queries: list[str], requests: int) -> dict[str, Any]:
    """In-process ASGI: concurrent query throughput, queue saturation and resource cleanup."""
    fds_before = open_fds()
    settings = Settings(
        api_auth_token=TOKEN,  # type: ignore[arg-type]
        embedding_dimensions=256,
        chunk_strategy="paragraph",
        chunk_size=500,
        api_rate_limit_per_minute=0,
        api_auth_max_failures=1000,
        api_ingest_queue_size=4,
        api_ingest_workers=1,
        api_max_in_flight=512,
    )
    auth = {"Authorization": f"Bearer {TOKEN}"}
    app = create_app(settings, components=ApiComponents())
    result: dict[str, Any] = {}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://bench") as client:
            names = sorted(corpus)
            for name in names:  # index the query corpus first, one task at a time
                accepted = await client.post(
                    "/api/v1/documents",
                    headers=auth,
                    files={"file": (name, corpus[name].encode(), "text/plain")},
                )
                await wait_for_task(client, auth, accepted.json()["task_id"])
            # Queue saturation: a burst far larger than workers + queue slots.
            burst = [
                client.post(
                    "/api/v1/documents",
                    headers=auth,
                    files={"file": (f"burst{i}-{n}", corpus[n].encode(), "text/plain")},
                )
                for i, n in enumerate(names * 3)
            ]
            replies = await asyncio.gather(*burst)
            codes = sorted(r.status_code for r in replies)
            task_ids = [r.json()["task_id"] for r in replies if r.status_code == 202]
            for task_id in task_ids:
                await wait_for_task(client, auth, task_id)
            result["queue_saturation"] = {
                "submitted": len(replies),
                "accepted_202": codes.count(202),
                "rejected_503": codes.count(503),
                "other": len(codes) - codes.count(202) - codes.count(503),
            }
            staged = [p for p in app.state.rag.staging.rglob("*") if p.is_file()]
            result["queue_saturation"]["leftover_temp_files"] = len(staged)
            for level in (1, 8, 32):
                durations: list[float] = []
                outcomes: dict[str, int] = {}
                gate = asyncio.Semaphore(level)

                async def one(
                    question: str,
                    durations: list[float] = durations,
                    gate: asyncio.Semaphore = gate,
                    outcomes: dict[str, int] = outcomes,
                ) -> int:
                    async with gate:
                        began = time.perf_counter()
                        r = await client.post(
                            "/api/v1/query", headers=auth, json={"question": question}
                        )
                        durations.append(time.perf_counter() - began)
                        status = str(r.json().get("status", "error"))
                        outcomes[status] = outcomes.get(status, 0) + 1
                        return r.status_code

                began = time.perf_counter()
                codes_q = await asyncio.gather(
                    *[one(queries[i % len(queries)]) for i in range(requests)]
                )
                wall = time.perf_counter() - began
                result[f"query_concurrency_{level}"] = stats(durations) | {
                    "requests": requests,
                    "throughput_rps": round(requests / wall, 1),
                    "status_200": codes_q.count(200),
                    "status_other": len(codes_q) - codes_q.count(200),
                    "outcomes": dict(sorted(outcomes.items())),
                }
    staging_gone = not app.state.rag.staging.exists()
    result["cleanup"] = {
        "staging_directory_removed": staging_gone,
        "open_fds_before": fds_before,
        "open_fds_after": open_fds(),
    }
    return result


async def run(scale: str, postgres_dsn: str | None) -> dict[str, Any]:
    """Run every benchmark and return the report."""
    cfg = SCALES[scale]
    rng = random.Random(SEED)
    words = vocabulary(rng)
    corpus = make_corpus(cfg["docs"], cfg["kb"], rng, words)
    queries = make_queries(corpus, words, rng, cfg["queries"])
    api_corpus = dict(sorted(corpus.items())[:10])
    api_queries = make_queries(api_corpus, words, rng, cfg["queries"])
    settings = Settings(embedding_dimensions=256, chunk_strategy="paragraph", chunk_size=500)
    report: dict[str, Any] = {
        "schema": 1,
        "scale": scale,
        "seed": SEED,
        "environment": environment(),
        "dataset": {
            "documents": len(corpus),
            "kilobytes_per_document": cfg["kb"],
            "total_megabytes": round(sum(len(t) for t in corpus.values()) / 1e6, 2),
            "queries": len(queries),
        },
        "notes": [
            "Offline stages only: lexical hashed embeddings, simulated extractive generator.",
            "No real LLM or embedding API latency is measured or implied.",
            "No timing thresholds are enforced; compare runs on the same machine only.",
        ],
        "stages": await bench_stages(corpus, cfg["reps"]),
    }
    embedder = HashingEmbeddingProvider(dimensions=256)
    memory_store = await open_store(settings, embedder)
    seconds, chunks = await index_corpus(corpus, embedder, memory_store)
    report["in_memory"] = {
        "ingest_seconds": round(seconds, 3),
        "chunks": chunks,
        "ingest_chunks_per_s": round(chunks / seconds),
        **await bench_retrieval("memory", settings, memory_store, queries, 2),
    }
    if postgres_dsn:
        pg_settings = settings.model_copy(
            update={"store_backend": "postgres", "postgres_dsn": postgres_dsn}
        )
        pg_store = await open_store(pg_settings, embedder)
        try:
            seconds, chunks = await index_corpus(corpus, embedder, pg_store)
            report["postgresql"] = {
                "ingest_seconds": round(seconds, 3),
                "chunks": chunks,
                "ingest_chunks_per_s": round(chunks / seconds),
                **await bench_retrieval("postgres", pg_settings, pg_store, queries, 1),
            }
        finally:
            if isinstance(pg_store, DocumentIndex):
                for name in corpus:
                    await pg_store.delete_source(f"memory://{name}")
            close = getattr(pg_store, "close", None)
            if close is not None:
                await close()
    else:
        report["postgresql"] = {"skipped": "set RAG_BENCH_POSTGRES_DSN to include PostgreSQL"}
    report["api"] = await bench_api(api_corpus, api_queries, cfg["api_requests"])
    return report


def markdown(report: dict[str, Any]) -> str:
    """Render the report as Markdown tables."""
    env, data = report["environment"], report["dataset"]
    lines = [
        f"# Benchmark report ({report['scale']})",
        "",
        f"{env['system']} {env['machine']} · Python {env['python']} · {env['cpu_count']} CPUs · "
        f"{env['memory_gib']} GiB · seed {report['seed']}",
        f"Dataset: {data['documents']} documents x ~{data['kilobytes_per_document']} KB "
        f"({data['total_megabytes']} MB), {data['queries']} queries",
        "",
        *(f"> {n}" for n in report["notes"]),
        "",
        "## Stages",
        "",
        "| stage | median ms | p95 ms | throughput |",
        "| --- | --- | --- | --- |",
    ]
    for name, s in report["stages"].items():
        rate = (
            (s.get("mb_per_s") and f"{s['mb_per_s']} MB/s")
            or (s.get("chunks_per_s") and (f"{s['chunks_per_s']} chunks/s"))
            or f"{s.get('texts_per_s')} texts/s"
        )
        lines.append(f"| {name} | {s['median_ms']} | {s['p95_ms']} | {rate} |")
    for key, title in (("in_memory", "In-memory store"), ("postgresql", "PostgreSQL + pgvector")):
        section = report[key]
        lines += ["", f"## {title}", ""]
        if "skipped" in section:
            lines.append(f"Skipped: {section['skipped']}.")
            continue
        lines.append(
            f"Ingest: {section['chunks']} chunks in {section['ingest_seconds']} s "
            f"({section['ingest_chunks_per_s']} chunks/s)"
        )
        lines += ["", "| operation | median ms | p95 ms | queries/s |", "| --- | --- | --- | --- |"]
        for op in ("lexical", "vector", "hybrid", "rag_end_to_end_simulated"):
            s = section[op]
            lines.append(f"| {op} | {s['median_ms']} | {s['p95_ms']} | {s.get('qps', '')} |")
    api = report["api"]
    lines += ["", "## HTTP API (in-process ASGI, simulated generator)", ""]
    lines += [
        "| load | median ms | p95 ms | requests/s | non-200 | outcomes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for level in (1, 8, 32):
        s = api[f"query_concurrency_{level}"]
        lines.append(
            f"| concurrency {level} | {s['median_ms']} | {s['p95_ms']} | {s['throughput_rps']} | "
            f"{s['status_other']} | {s['outcomes']} |"
        )
    q = api["queue_saturation"]
    lines += [
        "",
        "The ASGI app runs in one process on one event loop: concurrency levels measure "
        "scheduling overhead, not parallel speed-up.",
        f"Queue saturation (1 worker, 4 slots): {q['submitted']} uploads → {q['accepted_202']} "
        f"accepted, {q['rejected_503']} rejected with 503, leftover temp files: "
        f"{q['leftover_temp_files']}",
        f"Cleanup: staging directory removed = {api['cleanup']['staging_directory_removed']}; "
        f"open fds {api['cleanup']['open_fds_before']} → {api['cleanup']['open_fds_after']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="rag-document-pipeline local benchmarks")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--out-dir", type=Path, default=None, help="write report.json / report.md")
    args = parser.parse_args(argv)
    report = asyncio.run(run(args.scale, os.environ.get("RAG_BENCH_POSTGRES_DSN")))
    text = markdown(report)
    sys.stdout.write(text)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (args.out_dir / "report.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
