"""A versioned end-to-end RAG evaluation suite with reproducible JSON and Markdown reports.

Three things are measured **separately** and never blended into one score:

1. **Retrieval accuracy**: Hit@K, Precision@K, Recall@K, MRR, nDCG@K against chunk-level
   judgments, over answerable cases.
2. **Structural grounding**: whether every citation of an answer points at supplied evidence
   (validity), whether the cited chunks are the judged ones (attribution), and how much of the
   judged evidence reached the context (coverage).
3. **Answer / abstain decisions**: answerable questions handled, correct abstentions, false
   answers and false abstentions.

*Semantic answer correctness is deliberately not measured.* The offline generator is a
simulation that quotes retrieved text, so no number here says anything about whether an answer
is true. The report states this explicitly.

Everything is deterministic: no clocks, no randomness, no network. Identical inputs produce a
byte-identical JSON report.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, model_validator

from rag_pipeline.domain import RetrievalQuery
from rag_pipeline.domain.primitives import DomainModel
from rag_pipeline.evaluation.dataset import EvalDocument, Judgment
from rag_pipeline.rag import EvidenceItem, EvidencePolicy, RagAnswer, RagPipeline, TerminationReason
from rag_pipeline.retrieval import Retriever

SCHEMA_VERSION = 1
MAX_DOCUMENTS = 40
MAX_CASES = 200
SEMANTIC_NOTE = (
    "Semantic answer correctness is NOT measured: the offline generator is a simulation that "
    "quotes retrieved text. Citation validity is structural, not entailment."
)


def _round(value: float) -> float:
    return round(value, 6)


Rate = Annotated[float, BeforeValidator(_round), Field(ge=0.0, le=1.0)]


class SuiteCase(DomainModel):
    """A question with the behaviour a careful system should show."""

    case_id: str
    question: str
    category: str
    expect: Literal["answer", "abstain"]
    judgments: tuple[Judgment, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> "SuiteCase":
        if self.expect == "answer" and not self.judgments:
            msg = f"{self.case_id}: answerable cases need judgments"
            raise ValueError(msg)
        if self.expect == "abstain" and self.judgments:
            msg = f"{self.case_id}: abstain cases must not have judgments"
            raise ValueError(msg)
        return self


class EvalSuite(DomainModel):
    """A bounded, versioned corpus plus cases."""

    name: str
    version: str
    description: str
    documents: tuple[EvalDocument, ...] = Field(max_length=MAX_DOCUMENTS)
    cases: tuple[SuiteCase, ...] = Field(max_length=MAX_CASES)

    @model_validator(mode="after")
    def _unique(self) -> "EvalSuite":
        ids = [c.case_id for c in self.cases]
        names = [d.name for d in self.documents]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            msg = "case ids and document names must be unique"
            raise ValueError(msg)
        known = set(names)
        for case in self.cases:
            for judgment in case.judgments:
                if judgment.document not in known:
                    msg = f"{case.case_id}: judgment names an unknown document"
                    raise ValueError(msg)
        return self

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of the whole suite (documents, cases, version)."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


class EvalThresholds(DomainModel):
    """Explicit pass/fail floors and ceilings. They are *regression guards*, not quality claims."""

    min_hit_at_k: Annotated[float, Field(ge=0, le=1)] = 0.0
    min_mrr: Annotated[float, Field(ge=0, le=1)] = 0.0
    min_correct_abstention_rate: Annotated[float, Field(ge=0, le=1)] = 0.0
    max_false_answer_rate: Annotated[float, Field(ge=0, le=1)] = 1.0
    min_answerable_handled_rate: Annotated[float, Field(ge=0, le=1)] = 0.0
    min_citation_validity_rate: Annotated[float, Field(ge=0, le=1)] = 1.0
    min_source_attribution_rate: Annotated[float, Field(ge=0, le=1)] = 0.0


class RetrievalScores(DomainModel):
    """Means over the answerable cases of a group."""

    cases: int
    hit_at_k: Rate
    precision_at_k: Rate
    recall_at_k: Rate
    mrr: Rate
    ndcg_at_k: Rate


class CaseOutcome(DomainModel):
    """What happened for one case in one mode (no passages, no answer text)."""

    case_id: str
    category: str
    expect: Literal["answer", "abstain"]
    status: str
    correct: bool
    supported: bool | None = None  # answer-expected only: answered AND cited a judged chunk
    citations: int = 0
    citations_to_judged: int = 0
    coverage: Rate | None = None  # share of judgments present in the context sent to the model
    contexts: int = 0
    dropped_for_budget: int = 0
    context_tokens_estimate: int = 0


class GroupSummary(DomainModel):
    """Per-category decision accuracy."""

    category: str
    expect: Literal["answer", "abstain"]
    cases: int
    correct: int
    rate: Rate


class ModeResult(DomainModel):
    """Every measurement for one retrieval mode."""

    mode: str
    retrieval: RetrievalScores
    retrieval_by_category: Mapping[str, RetrievalScores]
    answerable_handled_rate: Rate  # answer-expected: answered AND supported by a judged chunk
    correct_abstention_rate: Rate  # abstain-expected: abstained
    false_answer_rate: Rate  # abstain-expected but answered
    false_abstention_rate: Rate  # answer-expected but abstained / no result / budget exhausted
    citation_validity_rate: Rate  # answers whose citations validated / answers that were produced
    source_attribution_rate: Rate  # citations pointing at judged chunks / citations
    evidence_coverage_mean: Rate  # mean judged-evidence coverage of the context, answer cases
    mean_contexts: float
    mean_context_tokens_estimate: float
    categories: tuple[GroupSummary, ...]
    failures: tuple[str, ...]
    outcomes: tuple[CaseOutcome, ...]


class SuiteReport(DomainModel):
    """Reproducible report. Contains no timestamps, paths, passages or answers."""

    schema_version: int = SCHEMA_VERSION
    suite: str
    suite_version: str
    suite_sha256: str
    cases: int
    documents: int
    k: int
    embedding: str
    generator: str
    policy: EvidencePolicy
    notes: tuple[str, ...]
    thresholds: EvalThresholds
    gated_mode: str
    threshold_failures: tuple[str, ...]
    modes: tuple[ModeResult, ...]

    @property
    def passed(self) -> bool:
        """Whether every threshold held for the gated mode."""
        return not self.threshold_failures

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, fixed indentation, trailing newline."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """A human-readable rendering of the same data."""
        out = [
            f"# RAG evaluation: {self.suite} v{self.suite_version}",
            "",
            f"`sha256:{self.suite_sha256[:16]}…` · {self.cases} cases · {self.documents} documents "
            f"· K={self.k} · embeddings: {self.embedding} · generator: {self.generator}",
            "",
            *(f"> {note}" for note in self.notes),
            "",
        ]
        verdict = "PASS" if self.passed else "FAIL"
        out.append(f"**Thresholds ({self.gated_mode} mode): {verdict}**")
        out.extend(f"- {failure}" for failure in self.threshold_failures)
        out.append("")
        out.append("## Summary by mode")
        out.append("")
        out.append(
            f"| mode | Hit@{self.k} | P@{self.k} | R@{self.k} | MRR | nDCG@{self.k} | answerable "
            "handled | correct abstention | false answer | false abstention | citation validity "
            "| attribution | coverage |"
        )
        out.append("|" + " --- |" * 13)
        for m in self.modes:
            r = m.retrieval
            out.append(
                f"| {m.mode} | {r.hit_at_k:.2f} | {r.precision_at_k:.2f} | {r.recall_at_k:.2f} | "
                f"{r.mrr:.2f} | {r.ndcg_at_k:.2f} | {m.answerable_handled_rate:.0%} | "
                f"{m.correct_abstention_rate:.0%} | {m.false_answer_rate:.0%} | "
                f"{m.false_abstention_rate:.0%} | {m.citation_validity_rate:.0%} | "
                f"{m.source_attribution_rate:.0%} | {m.evidence_coverage_mean:.0%} |"
            )
        for m in self.modes:
            out += ["", f"## {m.mode}: decisions by category", ""]
            out.append("| category | expected | correct | rate |")
            out.append("| --- | --- | --- | --- |")
            out.extend(
                f"| {c.category} | {c.expect} | {c.correct}/{c.cases} | {c.rate:.0%} |"
                for c in m.categories
            )
            if m.retrieval_by_category:
                out += ["", f"Retrieval by category ({m.mode}):", ""]
                out.append(
                    f"| category | cases | Hit@{self.k} | R@{self.k} | MRR | nDCG@{self.k} |"
                )
                out.append("| --- | --- | --- | --- | --- | --- |")
                out.extend(
                    f"| {name} | {s.cases} | {s.hit_at_k:.2f} | {s.recall_at_k:.2f} | "
                    f"{s.mrr:.2f} | {s.ndcg_at_k:.2f} |"
                    for name, s in sorted(m.retrieval_by_category.items())
                )
            out += ["", f"Failures: {', '.join(m.failures) or 'none'}"]
        return "\n".join(out) + "\n"


# -- scoring --------------------------------------------------------------------------------


def _matches(judgment: Judgment, source_uri: str, text: str) -> bool:
    return source_uri == f"memory://{judgment.document}" and judgment.marker.lower() in text.lower()


def _dcg(gains: Sequence[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def _retrieval_case(
    case: SuiteCase, ranked: Sequence[tuple[str, str]], k: int
) -> tuple[float, float, float, float, float]:
    """``(hit, precision, recall, reciprocal rank, ndcg)`` for one case at cutoff ``k``."""
    satisfied: set[int] = set()
    gains: list[int] = []
    hit_positions: list[int] = []
    for position, (uri, text) in enumerate(ranked[:k]):
        gain = 0
        for index, judgment in enumerate(case.judgments):
            if index not in satisfied and _matches(judgment, uri, text):
                satisfied.add(index)
                gain = judgment.gain
                hit_positions.append(position)
                break
        gains.append(gain)
    ideal = sorted((j.gain for j in case.judgments), reverse=True)[:k]
    return (
        1.0 if hit_positions else 0.0,
        len(hit_positions) / k,
        len(hit_positions) / len(case.judgments),
        1.0 / (hit_positions[0] + 1) if hit_positions else 0.0,
        _dcg(gains) / _dcg(ideal),
    )


def _mean_scores(rows: Sequence[tuple[float, float, float, float, float]]) -> RetrievalScores:
    n = len(rows)
    cols = [sum(r[i] for r in rows) / n if n else 0.0 for i in range(5)]
    return RetrievalScores(
        cases=n,
        hit_at_k=cols[0],
        precision_at_k=cols[1],
        recall_at_k=cols[2],
        mrr=cols[3],
        ndcg_at_k=cols[4],
    )


def _outcome(case: SuiteCase, answer: RagAnswer) -> CaseOutcome:
    answered = answer.status is TerminationReason.ANSWERED
    judged = 0
    for citation in answer.citations:
        if any(_matches(j, citation.source_uri, citation.excerpt) for j in case.judgments):
            judged += 1
    evidence: Sequence[EvidenceItem] = answer.evidence
    covered = [any(_matches(j, e.source_uri, e.text) for e in evidence) for j in case.judgments]
    supported = (answered and judged > 0) if case.expect == "answer" else None
    return CaseOutcome(
        case_id=case.case_id,
        category=case.category,
        expect=case.expect,
        status=answer.status.value,
        correct=bool(supported) if case.expect == "answer" else not answered,
        supported=supported,
        citations=len(answer.citations),
        citations_to_judged=judged,
        coverage=(sum(covered) / len(covered)) if covered else None,
        contexts=len(evidence),
        dropped_for_budget=answer.dropped_for_budget,
        context_tokens_estimate=answer.context_tokens_estimate,
    )


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def _summarise(
    mode: str,
    suite: EvalSuite,
    rankings: Mapping[str, Sequence[tuple[str, str]]],
    outcomes: Sequence[CaseOutcome],
    k: int,
) -> ModeResult:
    scored = {
        c.case_id: _retrieval_case(c, rankings[c.case_id], k) for c in suite.cases if c.judgments
    }
    by_category: dict[str, list[tuple[float, float, float, float, float]]] = {}
    for c in suite.cases:
        if c.case_id in scored:
            by_category.setdefault(c.category, []).append(scored[c.case_id])
    answerable = [o for o in outcomes if o.expect == "answer"]
    abstain = [o for o in outcomes if o.expect == "abstain"]
    produced = [o for o in outcomes if o.status in ("answered", "generation_rejected")]
    cited = sum(o.citations for o in outcomes if o.status == "answered")
    cited_judged = sum(o.citations_to_judged for o in outcomes if o.status == "answered")
    coverages = [o.coverage for o in answerable if o.coverage is not None]
    groups: dict[tuple[str, str], list[CaseOutcome]] = {}
    for o in outcomes:
        groups.setdefault((o.category, o.expect), []).append(o)
    return ModeResult(
        mode=mode,
        retrieval=_mean_scores(list(scored.values())),
        retrieval_by_category={n: _mean_scores(r) for n, r in sorted(by_category.items())},
        answerable_handled_rate=_ratio(sum(o.correct for o in answerable), len(answerable)),
        correct_abstention_rate=_ratio(sum(o.correct for o in abstain), len(abstain)),
        false_answer_rate=_ratio(sum(o.status == "answered" for o in abstain), len(abstain)),
        false_abstention_rate=_ratio(
            sum(o.status != "answered" for o in answerable), len(answerable)
        ),
        citation_validity_rate=_ratio(sum(o.status == "answered" for o in produced), len(produced))
        if produced
        else 1.0,
        source_attribution_rate=_ratio(cited_judged, cited),
        evidence_coverage_mean=_ratio(sum(coverages), len(coverages)),
        mean_contexts=_ratio(sum(o.contexts for o in outcomes), len(outcomes)),
        mean_context_tokens_estimate=_ratio(
            sum(o.context_tokens_estimate for o in outcomes), len(outcomes)
        ),
        categories=tuple(
            GroupSummary(
                category=cat,
                expect=exp,  # type: ignore[arg-type]
                cases=len(rows),
                correct=sum(r.correct for r in rows),
                rate=_ratio(sum(r.correct for r in rows), len(rows)),
            )
            for (cat, exp), rows in sorted(groups.items())
        ),
        failures=tuple(o.case_id for o in outcomes if not o.correct),
        outcomes=tuple(outcomes),
    )


def check_thresholds(mode: ModeResult, t: EvalThresholds) -> tuple[str, ...]:
    """Human-readable failures; empty when every threshold held."""
    checks = (
        ("Hit@K", mode.retrieval.hit_at_k, t.min_hit_at_k, ">="),
        ("MRR", mode.retrieval.mrr, t.min_mrr, ">="),
        (
            "correct abstention rate",
            mode.correct_abstention_rate,
            t.min_correct_abstention_rate,
            ">=",
        ),
        ("false answer rate", mode.false_answer_rate, t.max_false_answer_rate, "<="),
        (
            "answerable handled rate",
            mode.answerable_handled_rate,
            t.min_answerable_handled_rate,
            ">=",
        ),
        ("citation validity rate", mode.citation_validity_rate, t.min_citation_validity_rate, ">="),
        (
            "source attribution rate",
            mode.source_attribution_rate,
            t.min_source_attribution_rate,
            ">=",
        ),
    )
    failures = []
    for name, value, bound, op in checks:
        ok = value >= bound if op == ">=" else value <= bound
        if not ok:
            failures.append(f"{name} {value:.3f} violates {op} {bound:.3f}")
    return tuple(failures)


async def evaluate_suite(
    suite: EvalSuite,
    *,
    retrievers: Mapping[str, Retriever],
    pipelines: Mapping[str, RagPipeline],
    policy: EvidencePolicy,
    embedding: str,
    generator: str,
    k: int = 5,
    thresholds: EvalThresholds | None = None,
    gated_mode: str = "hybrid",
    extra_notes: Sequence[str] = (),
) -> SuiteReport:
    """Run every case through every mode: raw retrieval for ranking metrics, then the pipeline."""
    thresholds = thresholds or EvalThresholds()
    results: list[ModeResult] = []
    for mode in sorted(retrievers):
        rankings: dict[str, list[tuple[str, str]]] = {}
        outcomes: list[CaseOutcome] = []
        for case in suite.cases:
            found = await retrievers[mode].retrieve(
                RetrievalQuery(text=case.question, top_k=k, min_score=-1.0)
            )
            rankings[case.case_id] = [(r.chunk.source_uri, r.chunk.text) for r in found]
            outcomes.append(_outcome(case, await pipelines[mode].ask(case.question)))
        results.append(_summarise(mode, suite, rankings, outcomes, k))
    gated = next((m for m in results if m.mode == gated_mode), results[0])
    return SuiteReport(
        suite=suite.name,
        suite_version=suite.version,
        suite_sha256=suite.fingerprint(),
        cases=len(suite.cases),
        documents=len(suite.documents),
        k=k,
        embedding=embedding,
        generator=generator,
        policy=policy,
        notes=(SEMANTIC_NOTE, suite.description, *extra_notes),
        thresholds=thresholds,
        gated_mode=gated.mode,
        threshold_failures=check_thresholds(gated, thresholds),
        modes=tuple(results),
    )
