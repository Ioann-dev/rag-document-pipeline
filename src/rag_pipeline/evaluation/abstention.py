"""Evaluation of evidence acceptance: does the system answer when it should and abstain when not?

The thresholds under test come from :class:`EvidencePolicy` defaults chosen *before* looking at
these cases and are never tuned to them. A threshold sweep is reported so the trade-off is
visible instead of a single flattering operating point. Cases the policy cannot handle
(on-topic questions with no real answer, keyword-stuffed decoys) are included on purpose and
reported as failures: acceptance gating is a first filter, not a truth detector.

All numbers come from a tiny synthetic corpus and a lexical (hashed) embedder. They check the
machinery and expose its blind spots; they say nothing about production quality.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

from rag_pipeline.domain import RetrievalQuery
from rag_pipeline.domain.primitives import DomainModel
from rag_pipeline.evaluation.dataset import (
    EvalDocument,
    EvalQuery,
    Judgment,
    default_dataset,
)
from rag_pipeline.evaluation.metrics import match_judgments
from rag_pipeline.rag.evidence import EvidencePolicy, assess
from rag_pipeline.retrieval.interfaces import Retriever

DECOY = "keyword_stuffing.txt"
Category = Literal[
    "answerable_original",
    "answerable_heldout",
    "unrelated",
    "vague",
    "adjacent_missing_answer",
    "keyword_stuffed_decoy",
    "original_negative",
]


def _round(value: float) -> float:
    return round(value, 6)


Rate = Annotated[float, BeforeValidator(_round), Field(ge=0.0, le=1.0)]


class AbstentionCase(DomainModel):
    """A question with the outcome a careful system should produce."""

    case_id: str
    question: str
    category: Category
    expect: Literal["answer", "abstain"]
    judgments: tuple[Judgment, ...] = ()


class AbstentionDataset(DomainModel):
    """Corpus (the Phase 3 corpus plus one decoy) and cases."""

    documents: tuple[EvalDocument, ...]
    cases: tuple[AbstentionCase, ...]


_DECOY_TEXT = (
    "tides moon spring neap sourdough starter dns tls compost roses caffeine movable type "
    "risotto mars certificate handshake resolver pruning sleep interest rate"
)

_H = "answerable_heldout"
_U = "unrelated"
_V = "vague"
_A = "adjacent_missing_answer"
_D = "keyword_stuffed_decoy"
_CASES: tuple[tuple[str, str, str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "h01",
        "how often should I turn a compost pile",
        _H,
        "answer",
        (("garden_composting.txt", "every two weeks"),),
    ),
    (
        "h02",
        "who signs the server certificate in a handshake",
        _H,
        "answer",
        (("network_tls.txt", "certificate authority"),),
    ),
    (
        "h03",
        "what is the half life of caffeine",
        _H,
        "answer",
        (("health_sleep.txt", "half life"),),
    ),
    (
        "h04",
        "which cut angle should be used when pruning roses",
        _H,
        "answer",
        (("garden_pruning.txt", "slant"),),
    ),
    (
        "h05",
        "how are movable type letters inked and pressed onto paper",
        _H,
        "answer",
        (("history_printing.txt", "inked"),),
    ),
    (
        "h06",
        "when do neap tides happen",
        _H,
        "answer",
        (("astronomy_tides.txt", "neap tides occur"),),
    ),
    (
        "h07",
        "what makes risotto creamy",
        _H,
        "answer",
        (("cooking_risotto.txt", "creamy texture"),),
    ),
    (
        "h08",
        "why does mars have a thin atmosphere",
        _H,
        "answer",
        (("astronomy_mars.txt", "thin atmosphere"),),
    ),
    (
        "u01",
        "how do I reset my router password",
        _U,
        "abstain",
        (),
    ),
    (
        "u02",
        "who won the world cup in 2010",
        _U,
        "abstain",
        (),
    ),
    (
        "u03",
        "recipe for chocolate cake",
        _U,
        "abstain",
        (),
    ),
    (
        "u04",
        "explain the theory of relativity",
        _U,
        "abstain",
        (),
    ),
    (
        "u05",
        "best programming language for beginners",
        _U,
        "abstain",
        (),
    ),
    (
        "u06",
        "how tall is mount everest",
        _U,
        "abstain",
        (),
    ),
    (
        "v01",
        "what does it say",
        _V,
        "abstain",
        (),
    ),
    (
        "v02",
        "tell me more about that",
        _V,
        "abstain",
        (),
    ),
    (
        "v03",
        "how long",
        _V,
        "abstain",
        (),
    ),
    (
        "v04",
        "what about the other one",
        _V,
        "abstain",
        (),
    ),
    (
        "a01",
        "how many moons does mars have",
        _A,
        "abstain",
        (),
    ),
    (
        "a02",
        "how long does sourdough bake in the oven",
        _A,
        "abstain",
        (),
    ),
    (
        "a03",
        "which dns server is fastest",
        _A,
        "abstain",
        (),
    ),
    (
        "a04",
        "what is the tidal range at neap tides in meters",
        _A,
        "abstain",
        (),
    ),
    (
        "d01",
        "which tls roses compost caffeine facts matter",
        _D,
        "abstain",
        (),
    ),
    (
        "d02",
        "sleep interest rate pruning handshake",
        _D,
        "abstain",
        (),
    ),
)


def abstention_dataset() -> AbstentionDataset:
    """The Phase 3 corpus plus a keyword-stuffed decoy, with held-out and adversarial cases."""
    base = default_dataset()
    cases = [
        AbstentionCase(
            case_id=q.query_id,
            question=q.text,
            category="original_negative" if q.negative else "answerable_original",
            expect="abstain" if q.negative else "answer",
            judgments=q.judgments,
        )
        for q in base.queries
        if q.kind != "multi"
    ]
    cases += [
        AbstentionCase(
            case_id=cid,
            question=text,
            category=category,  # type: ignore[arg-type]
            expect=expect,  # type: ignore[arg-type]
            judgments=tuple(Judgment(document=d, marker=m) for d, m in judged),
        )
        for cid, text, category, expect, judged in _CASES
    ]
    return AbstentionDataset(
        documents=(*base.documents, EvalDocument(name=DECOY, text=_DECOY_TEXT)),
        cases=tuple(cases),
    )


class CategoryResult(DomainModel):
    """Outcome counts for one category in one mode."""

    category: Category
    expect: Literal["answer", "abstain"]
    cases: int
    answered: int  # at least min_evidence_chunks accepted
    correct: int  # expect=answer: answered with a relevant chunk; expect=abstain: abstained
    contaminated: int  # answered using the keyword-stuffed decoy
    rate: Rate  # correct / cases


class ModeAbstention(DomainModel):
    """Everything measured for one retrieval mode at the policy under test."""

    mode: str
    categories: tuple[CategoryResult, ...]
    answerable_correct_rate: Rate
    abstain_correct_rate: Rate
    failures: tuple[str, ...]


class SweepPoint(DomainModel):
    """The effect of one threshold value on the two error directions."""

    parameter: str
    value: float
    answerable_correct_rate: Rate
    abstain_correct_rate: Rate


class AbstentionReport(DomainModel):
    """Deterministic report: identical inputs give an identical report."""

    disclaimer: str
    cases: int
    policy: EvidencePolicy
    modes: tuple[ModeAbstention, ...]
    sweep: tuple[SweepPoint, ...]
    unfiltered_false_answer_rate: Rate  # abstain-expected cases that still retrieved something

    def render(self) -> str:
        """Fixed-width text report."""
        lines = [
            "EVIDENCE ABSTENTION EVALUATION (synthetic data, lexical hashed embeddings)",
            self.disclaimer,
            f"cases={self.cases}; policy defaults were fixed before these cases were written",
            f"baseline without any policy: {self.unfiltered_false_answer_rate:.0%} of the "
            "abstain-expected questions would still be answered (retrieval returned something)",
            "",
        ]
        for mode in self.modes:
            lines.append(
                f"[{mode.mode}] answerable handled {mode.answerable_correct_rate:.0%}; "
                f"abstained correctly {mode.abstain_correct_rate:.0%}"
            )
            for c in mode.categories:
                extra = f"  contaminated={c.contaminated}" if c.contaminated else ""
                lines.append(
                    f"    {c.category:<26} expect={c.expect:<7} {c.correct:>2}/{c.cases:<2} "
                    f"({c.rate:.0%}){extra}"
                )
            if mode.failures:
                lines.append("    failures: " + ", ".join(mode.failures))
            lines.append("")
        lines.append("threshold sweep on the hybrid mode (min_term_coverage; others at default):")
        lines.append(f"    {'value':>6} {'answerable ok':>14} {'abstain ok':>11}")
        lines.extend(
            f"    {p.value:>6.2f} {p.answerable_correct_rate:>14.0%} "
            f"{p.abstain_correct_rate:>11.0%}"
            for p in self.sweep
        )
        return "\n".join(lines)


DISCLAIMER = (
    "Acceptance gating filters evidence with no lexical or geometric support. It cannot detect "
    "on-topic text that does not answer, keyword-stuffed decoys, or real ambiguity; those cases "
    "are included below and reported as failures. Not evidence of real-world quality."
)


async def _evaluate_mode(
    mode: str,
    retriever: Retriever,
    cases: Sequence[AbstentionCase],
    policy: EvidencePolicy,
    pool: int,
) -> ModeAbstention:
    tallies: dict[str, dict[str, int]] = {}
    failures: list[str] = []
    for case in cases:
        results = await retriever.retrieve(
            RetrievalQuery(text=case.question, top_k=pool, min_score=-1.0)
        )
        decisions = assess(case.question, results, policy)
        accepted = [r for r, d in zip(results, decisions, strict=True) if d.accepted]
        answered = len(accepted) >= policy.min_evidence_chunks
        probe = EvalQuery(
            query_id=case.case_id, text=case.question, kind="x", judgments=case.judgments
        )
        supported = answered and any(m is not None for m in match_judgments(probe, accepted))
        correct = supported if case.expect == "answer" else not answered
        tally = tallies.setdefault(
            case.category, {"cases": 0, "answered": 0, "correct": 0, "contaminated": 0}
        )
        tally["cases"] += 1
        tally["answered"] += answered
        tally["correct"] += correct
        tally["contaminated"] += answered and any(
            r.chunk.source_uri == f"memory://{DECOY}" for r in accepted
        )
        if not correct:
            failures.append(case.case_id)
    expectations: dict[str, str] = {c.category: c.expect for c in cases}
    categories = tuple(
        CategoryResult(
            category=category,  # type: ignore[arg-type]
            expect=expectations[category],  # type: ignore[arg-type]
            cases=t["cases"],
            answered=t["answered"],
            correct=t["correct"],
            contaminated=t["contaminated"],
            rate=t["correct"] / t["cases"],
        )
        for category, t in sorted(tallies.items())
    )
    return ModeAbstention(
        mode=mode,
        categories=categories,
        answerable_correct_rate=_group_rate(categories, "answer"),
        abstain_correct_rate=_group_rate(categories, "abstain"),
        failures=tuple(failures),
    )


def _group_rate(categories: Sequence[CategoryResult], expect: str) -> float:
    chosen = [c for c in categories if c.expect == expect]
    total = sum(c.cases for c in chosen)
    return sum(c.correct for c in chosen) / total if total else 0.0


async def evaluate_abstention(
    dataset: AbstentionDataset,
    retrievers: Mapping[str, Retriever],
    *,
    policy: EvidencePolicy,
    sweep_values: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    pool: int = 10,
) -> AbstentionReport:
    """Run every case through every retriever and the policy; no generation is involved."""
    modes = [
        await _evaluate_mode(name, retrievers[name], dataset.cases, policy, pool)
        for name in sorted(retrievers)
    ]
    sweep: list[SweepPoint] = []
    if "hybrid" in retrievers:
        for value in sweep_values:
            varied = policy.model_copy(update={"min_term_coverage": value})
            result = await _evaluate_mode(
                "hybrid", retrievers["hybrid"], dataset.cases, varied, pool
            )
            sweep.append(
                SweepPoint(
                    parameter="min_term_coverage",
                    value=value,
                    answerable_correct_rate=result.answerable_correct_rate,
                    abstain_correct_rate=result.abstain_correct_rate,
                )
            )
    unfiltered = 0.0
    if retrievers:
        anchor = retrievers["vector"] if "vector" in retrievers else next(iter(retrievers.values()))
        asked = [c for c in dataset.cases if c.expect == "abstain"]
        returned = 0
        for case in asked:
            found = await anchor.retrieve(
                RetrievalQuery(text=case.question, top_k=pool, min_score=-1.0)
            )
            returned += bool(found)
        unfiltered = returned / len(asked) if asked else 0.0
    return AbstentionReport(
        disclaimer=DISCLAIMER,
        cases=len(dataset.cases),
        policy=policy,
        modes=tuple(modes),
        sweep=tuple(sweep),
        unfiltered_false_answer_rate=unfiltered,
    )
