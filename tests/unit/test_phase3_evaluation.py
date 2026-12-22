import json
import math

import pytest

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import ErrorCode, PipelineException, RetrievalQuery
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.evaluation import (
    DISCLAIMER,
    EvalDataset,
    EvalDocument,
    EvalQuery,
    Judgment,
    default_dataset,
    evaluate_modes,
    match_judgments,
    query_metrics,
)
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.eval_cli import MODES, main, run_evaluation
from rag_pipeline.ingestion import IngestionService, InMemoryDocumentLoader
from rag_pipeline.processing import PlainTextParser
from rag_pipeline.storage import InMemoryVectorStore
from tests.factories import make_chunk, make_document, make_result

DOC = make_document(
    content="irrelevant filler\n\nalpha marker here\n\nbeta marker here\n\nalpha marker again",
    uri="memory://doc.txt",
)


def result(index: int, rank: int, uri_doc=None):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN201
    spans = [(0, 17), (19, 35), (37, 52), (54, 71)]
    start, end = spans[index]
    return make_result(make_chunk(uri_doc or DOC, index=index, start=start, end=end), rank=rank)


QUERY = EvalQuery(
    query_id="q",
    text="alpha beta",
    kind="exact",
    judgments=(
        Judgment(document="doc.txt", marker="alpha marker", gain=3),
        Judgment(document="doc.txt", marker="beta marker", gain=1),
    ),
)


class TestMetrics:
    def test_graded_metrics_match_hand_computation(self) -> None:
        ranked = [result(0, 1), result(1, 2), result(2, 3)]  # filler, alpha(gain 3), beta(gain 1)
        scores = query_metrics(QUERY, ranked, k=3)
        dcg = 7 / math.log2(3) + 1 / math.log2(4)
        ideal = 7 / math.log2(2) + 1 / math.log2(3)
        assert scores.hit == 1.0
        assert scores.precision == pytest.approx(2 / 3)
        assert scores.recall == 1.0
        assert scores.reciprocal_rank == 0.5
        assert scores.ndcg == pytest.approx(dcg / ideal)

    def test_perfect_ranking_has_ndcg_one_and_misses_score_zero(self) -> None:
        perfect = query_metrics(QUERY, [result(1, 1), result(2, 2)], k=2)
        assert perfect.ndcg == pytest.approx(1.0)
        miss = query_metrics(QUERY, [result(0, 1)], k=1)
        assert (miss.hit, miss.precision, miss.recall, miss.reciprocal_rank, miss.ndcg) == (0,) * 5

    def test_cutoff_changes_precision_and_recall(self) -> None:
        ranked = [result(0, 1), result(1, 2), result(2, 3)]
        at1, at3 = query_metrics(QUERY, ranked, k=1), query_metrics(QUERY, ranked, k=3)
        assert (at1.hit, at1.recall) == (0.0, 0.0)
        assert (at3.hit, at3.recall) == (1.0, 1.0)

    def test_a_judgment_is_satisfied_by_at_most_one_rank(self) -> None:
        ranked = [result(1, 1), result(3, 2)]  # two different chunks, both contain "alpha marker"
        assert match_judgments(QUERY, ranked) == [0, None]
        assert query_metrics(QUERY, ranked, k=2).recall == 0.5  # beta never found

    def test_other_documents_never_match(self) -> None:
        other = make_document(content=DOC.content, uri="memory://other.txt")
        assert match_judgments(QUERY, [result(1, 1, other)]) == [None]

    def test_negative_queries_have_no_metrics(self) -> None:
        negative = EvalQuery(query_id="n", text="x", kind="negative")
        assert negative.negative
        with pytest.raises(ValueError, match="negative"):
            query_metrics(negative, [], 3)


class TestDataset:
    async def test_every_judgment_resolves_to_a_real_chunk_and_negatives_have_none(self) -> None:
        dataset = default_dataset()
        embedder = HashingEmbeddingProvider(dimensions=64)
        store = InMemoryVectorStore()
        service = IngestionService(
            loader=InMemoryDocumentLoader(
                {d.name: d.text for d in dataset.documents}, max_bytes=10_000
            ),
            parser=PlainTextParser(),
            chunker=ParagraphChunker(max_chars=140),
            embedder=embedder,
            store=store,
        )
        await service.ingest([d.name for d in dataset.documents])
        chunks = [chunk for chunk, _ in store._entries.values()]
        for query in dataset.queries:
            for judgment in query.judgments:
                hits = [
                    c
                    for c in chunks
                    if c.source_uri == f"memory://{judgment.document}"
                    and judgment.marker.lower() in c.text.lower()
                ]
                assert hits, (query.query_id, judgment)
        kinds = {q.kind for q in dataset.queries}
        assert kinds == {"exact", "paraphrase", "multi", "negative"}
        assert sum(q.negative for q in dataset.queries) >= 4
        assert len({q.query_id for q in dataset.queries}) == len(dataset.queries)

    def test_dataset_is_original_synthetic_text(self) -> None:
        names = [d.name for d in default_dataset().documents]
        assert len(names) == len(set(names)) >= 10
        assert all(len(d.text) < 800 for d in default_dataset().documents)


class TestComparison:
    async def test_report_is_deterministic_and_complete(self) -> None:
        settings = Settings()
        first = await run_evaluation(settings)
        second = await run_evaluation(settings)
        assert first == second
        assert first.model_dump_json() == second.model_dump_json()
        assert [m.mode for m in first.modes] == sorted(MODES)
        assert first.disclaimer == DISCLAIMER
        assert "NOT evidence of semantic model quality" in first.render()
        assert (first.positive_queries, first.negative_queries) == (18, 4)
        for mode in first.modes:
            assert [c.k for c in mode.cutoffs] == [1, 3, 5]
            assert mode.negative.queries == 4
            for cutoff in mode.cutoffs:
                for value in (
                    cutoff.hit_rate,
                    cutoff.precision,
                    cutoff.recall,
                    cutoff.mrr,
                    cutoff.ndcg,
                ):
                    assert 0.0 <= value <= 1.0

    async def test_golden_values_for_the_builtin_dataset(self) -> None:
        """Pinned regression values. They change only if retrieval behaviour or data changes."""
        report = await run_evaluation(Settings())
        at5 = {m.mode: next(c for c in m.cutoffs if c.k == 5) for m in report.modes}
        expected = {
            "lexical": (0.888889, 0.861111),
            "vector": (0.888889, 0.763889),
            "hybrid": (0.944444, 0.824074),
        }
        for mode, (hit, mrr) in expected.items():
            assert at5[mode].hit_rate == pytest.approx(hit)
            assert at5[mode].mrr == pytest.approx(mrr)
        negatives = {m.mode: m.negative.with_results for m in report.modes}
        assert negatives == {"hybrid": 4, "lexical": 1, "vector": 4}

    async def test_rank_k_metrics_are_monotone_in_k(self) -> None:
        report = await run_evaluation(Settings())
        for mode in report.modes:
            hits = [c.hit_rate for c in mode.cutoffs]
            recalls = [c.recall for c in mode.cutoffs]
            assert hits == sorted(hits)
            assert recalls == sorted(recalls)

    async def test_threshold_removes_weak_vector_matches_for_negative_controls(self) -> None:
        strict = await run_evaluation(Settings(), min_score=0.5)
        vector = next(m for m in strict.modes if m.mode == "vector")
        assert vector.negative.with_results == 0

    async def test_invalid_arguments(self) -> None:
        with pytest.raises(PipelineException) as info:
            await evaluate_modes(default_dataset(), {}, chunks_indexed=0)
        assert info.value.error.code is ErrorCode.INVALID_INPUT
        with pytest.raises(PipelineException):
            await evaluate_modes(
                default_dataset(),
                {"x": _Empty()},
                chunks_indexed=0,
                k_values=(0,),
            )

    async def test_unindexable_corpus_is_reported(self) -> None:
        bad = EvalDataset(documents=(EvalDocument(name="p.txt", text="?!..."),), queries=())
        with pytest.raises(PipelineException, match="failed to index"):
            await run_evaluation(Settings(), dataset=bad)

    def test_cli_text_and_json_outputs(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([]) == 0
        text = capsys.readouterr().out
        assert text.startswith("RETRIEVAL EVALUATION (synthetic data)")
        assert "negative controls" in text
        assert main(["--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert [m["mode"] for m in payload["modes"]] == ["hybrid", "lexical", "vector"]

    def test_cli_reports_configuration_errors(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["--store", "postgres"]) == 1
        assert "postgres_dsn" in capsys.readouterr().err


class _Empty:
    async def retrieve(self, query: RetrievalQuery) -> tuple[()]:
        return ()
