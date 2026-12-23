"""The versioned RAG evaluation suite: metric maths, reproducibility, thresholds and the guard."""

import json
from pathlib import Path

import pytest

from rag_pipeline.evaluation import EvalSuite, EvalThresholds, SuiteCase, independent_suite
from rag_pipeline.evaluation.dataset import EvalDocument, Judgment
from rag_pipeline.evaluation.suite import _retrieval_case, check_thresholds
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.eval_cli import main, run_suite
from rag_pipeline.rag.evidence import EvidencePolicy, assess, stopword_ratio
from tests.unit.test_rag_core import result_for

PROSE = "The tides are caused by the pull of the moon on the oceans of the earth every day."
KEYWORDS = "volcano lava caldera glacier crevasse bees queen waggle suspension bridge arch roast"


class TestSuiteDefinition:
    def test_the_independent_suite_is_bounded_versioned_and_covers_the_required_categories(
        self,
    ) -> None:
        suite = independent_suite()
        assert suite.version == "1.0.0"
        assert len(suite.documents) <= 40 and len(suite.cases) <= 200
        categories = {c.category for c in suite.cases}
        assert {
            "paraphrase",
            "unrelated",
            "ambiguous",
            "conflicting_evidence",
            "keyword_decoy",
            "keyword_decoy_padded",
        } <= categories
        names = {d.name for d in suite.documents}
        assert all(j.document in names for c in suite.cases for j in c.judgments)

    def test_the_fingerprint_changes_with_any_content_change(self) -> None:
        suite = independent_suite()
        edited = suite.model_copy(update={"version": "1.0.1"})
        assert suite.fingerprint() == independent_suite().fingerprint()
        assert suite.fingerprint() != edited.fingerprint()

    @pytest.mark.parametrize(
        "cases",
        [
            (SuiteCase(case_id="a", question="q", category="c", expect="abstain"),) * 2,
            (
                SuiteCase(
                    case_id="a",
                    question="q",
                    category="c",
                    expect="answer",
                    judgments=(Judgment(document="missing.txt", marker="x"),),
                ),
            ),
        ],
    )
    def test_inconsistent_suites_are_rejected(self, cases: tuple[SuiteCase, ...]) -> None:
        with pytest.raises(ValueError, match=r"unique|unknown document"):
            EvalSuite(
                name="s",
                version="1",
                description="d",
                documents=(EvalDocument(name="d.txt", text="t"),),
                cases=cases,
            )

    def test_case_expectations_must_match_their_judgments(self) -> None:
        with pytest.raises(ValueError, match="need judgments"):
            SuiteCase(case_id="a", question="q", category="c", expect="answer")
        with pytest.raises(ValueError, match="must not have judgments"):
            SuiteCase(
                case_id="a",
                question="q",
                category="c",
                expect="abstain",
                judgments=(Judgment(document="d", marker="m"),),
            )


class TestRetrievalMetricMaths:
    def case(self) -> SuiteCase:
        return SuiteCase(
            case_id="x",
            question="q",
            category="c",
            expect="answer",
            judgments=(
                Judgment(document="a.txt", marker="alpha", gain=3),
                Judgment(document="b.txt", marker="beta", gain=1),
            ),
        )

    def test_perfect_ranking(self) -> None:
        ranked = [("memory://a.txt", "ALPHA fact"), ("memory://b.txt", "beta fact")]
        hit, precision, recall, rr, ndcg = _retrieval_case(self.case(), ranked, k=2)
        assert (hit, precision, recall, rr) == (1.0, 1.0, 1.0, 1.0)
        assert ndcg == pytest.approx(1.0)

    def test_late_and_partial_hits_are_scored_exactly(self) -> None:
        ranked = [("memory://z.txt", "noise"), ("memory://b.txt", "beta"), ("memory://z.txt", "n")]
        hit, precision, recall, rr, ndcg = _retrieval_case(self.case(), ranked, k=3)
        assert (hit, rr) == (1.0, 0.5)
        assert precision == pytest.approx(1 / 3) and recall == 0.5
        assert 0 < ndcg < 1

    def test_duplicates_do_not_inflate_recall_and_misses_score_zero(self) -> None:
        dup = [("memory://a.txt", "alpha")] * 3
        assert _retrieval_case(self.case(), dup, k=3)[2] == 0.5
        assert _retrieval_case(self.case(), [("memory://q.txt", "none")], k=1) == (0, 0, 0, 0, 0)


class TestReports:
    async def test_two_runs_produce_byte_identical_json(self) -> None:
        first = await run_suite(Settings(), independent_suite())
        second = await run_suite(Settings(), independent_suite())
        assert first.to_json() == second.to_json()
        assert first.to_markdown() == second.to_markdown()

    async def test_the_report_separates_concerns_and_contains_no_content(self) -> None:
        report = await run_suite(Settings(), independent_suite())
        text = report.to_json()
        data = json.loads(text)
        assert any("NOT measured" in n for n in data["notes"])
        mode = data["modes"][0]
        for key in (
            "retrieval",
            "citation_validity_rate",
            "source_attribution_rate",
            "false_answer_rate",
            "false_abstention_rate",
            "evidence_coverage_mean",
        ):
            assert key in mode
        assert "semantic" not in "".join(mode).lower()  # no semantic-correctness field
        # No passages, questions' answers or document text in the report.
        assert "nine in the morning" not in text and "waggle dance" not in text
        assert report.suite_sha256 in text

    async def test_conflicting_evidence_surfaces_both_sources(self) -> None:
        report = await run_suite(Settings(), independent_suite())
        hybrid = next(m for m in report.modes if m.mode == "hybrid")
        conflicts = [o for o in hybrid.outcomes if o.category == "conflicting_evidence"]
        assert conflicts and all(o.coverage == 1.0 and o.correct for o in conflicts)

    async def test_citation_validity_is_perfect_and_independent_of_answer_quality(self) -> None:
        report = await run_suite(Settings(), independent_suite())
        assert all(m.citation_validity_rate == 1.0 for m in report.modes)
        hybrid = next(m for m in report.modes if m.mode == "hybrid")
        assert hybrid.false_answer_rate > 0  # honest: validity does not imply correct behaviour

    async def test_impossible_thresholds_are_reported_as_failures(self) -> None:
        strict = EvalThresholds(
            max_false_answer_rate=0.0, min_hit_at_k=1.0, min_correct_abstention_rate=1.0
        )
        report = await run_suite(Settings(), independent_suite(), thresholds=strict)
        assert not report.passed
        assert any("false answer rate" in f for f in report.threshold_failures)
        assert check_thresholds(report.modes[0], EvalThresholds()) == ()


class TestCli:
    def test_suite_command_writes_reproducible_reports_and_enforces_thresholds(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
        code = main(
            ["--suite", "independent", "--json-out", str(out_json), "--markdown-out", str(out_md),
             "--enforce"]
        )  # fmt: skip
        capsys.readouterr()
        assert code == 0
        assert json.loads(out_json.read_text())["suite"] == "independent"
        assert out_md.read_text().startswith("# RAG evaluation: independent")
        again = tmp_path / "again.json"
        main(["--suite", "independent", "--json-out", str(again)])
        assert again.read_bytes() == out_json.read_bytes()


class TestKeywordListGuard:
    def test_stopword_share_separates_prose_from_keyword_dumps(self) -> None:
        assert stopword_ratio(PROSE)[1] > 0.3
        assert stopword_ratio(KEYWORDS)[1] == 0.0
        assert stopword_ratio("") == (0, 0.0)

    def decisions(self, text: str, policy: EvidencePolicy) -> bool:
        res = result_for(text)
        return assess("volcano lava caldera glacier", [res], policy)[0].accepted

    def test_dumps_are_rejected_with_a_reason_and_prose_is_not(self) -> None:
        policy = EvidencePolicy()
        decision = assess("volcano lava caldera glacier", [result_for(KEYWORDS)], policy)[0]
        assert not decision.accepted and "keyword-list-like" in decision.reason
        assert assess("tides moon oceans", [result_for(PROSE)], policy)[0].accepted

    def test_the_guard_can_be_disabled_and_ignores_short_fragments(self) -> None:
        off = EvidencePolicy(min_stopword_ratio=0.0)
        assert self.decisions(KEYWORDS, off)
        assert self.decisions(
            "volcano lava caldera glacier", EvidencePolicy()
        )  # too short to judge

    def test_padding_with_stopwords_defeats_the_guard_a_documented_limitation(self) -> None:
        padded = "the volcano and the lava of the caldera with a glacier in the crevasse for the"
        assert self.decisions(padded, EvidencePolicy())
