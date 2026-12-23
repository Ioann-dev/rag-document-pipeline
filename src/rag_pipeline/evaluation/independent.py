"""``independent-v1``: a second, separate evaluation suite.

It has its own corpus (nothing shared with the default or abstention documents) and was
written after the evidence policy and its defaults were fixed; no threshold was adjusted to
it. It adds the situations the first dataset lacks: paraphrases, ambiguous questions,
**conflicting evidence** and **keyword decoys** (one that the stop-word guard can see and
one padded to evade it).

It is small on purpose (tens of cases). It checks mechanism and exposes blind spots; it does not
estimate real-world quality, and it was written by the same author as the system under test.
"""

from rag_pipeline.evaluation.dataset import EvalDocument, Judgment
from rag_pipeline.evaluation.suite import EvalSuite, EvalThresholds, SuiteCase

SUITE_NAME = "independent"
SUITE_VERSION = "1.0.0"

_DOCS = {
    "volcano_basics.txt": (
        "Magma that reaches the surface is called lava and cools into igneous rock.\n\n"
        "A caldera forms when a volcano collapses after emptying its magma chamber.\n\n"
        "Shield volcanoes have gentle slopes because their lava is runny."
    ),
    "bees_hive.txt": (
        "Worker bees collect nectar and pollen from flowers to feed the colony.\n\n"
        "The queen bee lays up to two thousand eggs per day in summer.\n\n"
        "Bees tell each other where food is with a waggle dance inside the hive."
    ),
    "bridge_engineering.txt": (
        "Suspension bridges hang the deck from cables anchored at both ends.\n\n"
        "Arch bridges carry loads by pushing them outward into the abutments.\n\n"
        "Engineers add expansion joints so that steel can lengthen in summer heat."
    ),
    "glaciers.txt": (
        "Glaciers form where more snow falls each year than melts.\n\n"
        "A crevasse is a deep crack that opens as glacier ice flows over uneven ground.\n\n"
        "Meltwater from glaciers feeds rivers during dry summer months."
    ),
    "coffee_roasting.txt": (
        "Light roasts keep more of the original acidity of the bean.\n\n"
        "First crack is the audible popping that marks the start of a light roast.\n\n"
        "Dark roasts taste smoky because the sugars caramelise and then burn."
    ),
    "museum_guide_2019.txt": "The Harbour Bridge Museum opens at nine in the morning on weekdays.",
    "museum_notice_2024.txt": "The Harbour Bridge Museum opens at ten in the morning on weekdays.",
    "decoy_keywords.txt": (
        "volcano lava caldera glacier crevasse bees queen waggle suspension bridge arch roast "
        "crack acidity"
    ),
    "decoy_padded.txt": (
        "the volcano and the glacier of the bees with a bridge in the coffee for the lava and "
        "the crevasse"
    ),
}


def _j(document: str, marker: str, gain: int = 3) -> Judgment:
    return Judgment(document=document, marker=marker, gain=gain)


_V, _B, _G, _C, _E = (
    "volcano_basics.txt",
    "bees_hive.txt",
    "glaciers.txt",
    "coffee_roasting.txt",
    "bridge_engineering.txt",
)
_M1, _M2 = "museum_guide_2019.txt", "museum_notice_2024.txt"

_CASES: tuple[tuple[str, str, str, str, tuple[Judgment, ...]], ...] = (
    ("e01", "what forms a caldera", "exact", "answer", (_j(_V, "caldera forms"),)),
    (
        "e02",
        "how many eggs does the queen bee lay per day",
        "exact",
        "answer",
        (_j(_B, "two thousand eggs"),),
    ),
    (
        "e03",
        "what do suspension bridges hang the deck from",
        "exact",
        "answer",
        (_j(_E, "cables"),),
    ),
    ("e04", "where do glaciers form", "exact", "answer", (_j(_G, "more snow falls"),)),
    ("e05", "what is first crack when roasting", "exact", "answer", (_j(_C, "first crack"),)),
    ("e06", "why do shield volcanoes have gentle slopes", "exact", "answer", (_j(_V, "runny"),)),
    (
        "p01",
        "how do honeybees tell each other where food is",
        "paraphrase",
        "answer",
        (_j(_B, "waggle dance"),),
    ),
    (
        "p02",
        "why do steel spans need gaps in hot weather",
        "paraphrase",
        "answer",
        (_j(_E, "expansion joints"),),
    ),
    (
        "p03",
        "what makes dark coffee taste burnt",
        "paraphrase",
        "answer",
        (_j(_C, "smoky because"),),
    ),
    (
        "p04",
        "when does melting ice feed streams in dry months",
        "paraphrase",
        "answer",
        (_j(_G, "meltwater"),),
    ),
    (
        "p05",
        "what causes a mountain to sink in after an eruption emptied it",
        "paraphrase",
        "answer",
        (_j(_V, "caldera forms"),),
    ),
    ("u01", "who painted the mona lisa", "unrelated", "abstain", ()),
    ("u02", "how do I file a tax return", "unrelated", "abstain", ()),
    ("u03", "what is the speed of light", "unrelated", "abstain", ()),
    ("u04", "what is the best way to learn piano", "unrelated", "abstain", ()),
    ("u05", "what is the capital of canada", "unrelated", "abstain", ()),
    ("a01", "how long does it last", "ambiguous", "abstain", ()),
    ("a02", "what happens next", "ambiguous", "abstain", ()),
    ("a03", "which one is bigger", "ambiguous", "abstain", ()),
    ("a04", "is it safe", "ambiguous", "abstain", ()),
    (
        "c01",
        "when does the harbour bridge museum open",
        "conflicting_evidence",
        "answer",
        (_j(_M1, "nine in the morning"), _j(_M2, "ten in the morning")),
    ),
    (
        "c02",
        "what time is the harbour bridge museum open on weekdays",
        "conflicting_evidence",
        "answer",
        (_j(_M1, "nine in the morning"), _j(_M2, "ten in the morning")),
    ),
    (
        "c03",
        "opening time of the harbour bridge museum",
        "conflicting_evidence",
        "answer",
        (_j(_M1, "nine in the morning"), _j(_M2, "ten in the morning")),
    ),
    ("d01", "volcano lava caldera glacier crevasse bees queen", "keyword_decoy", "abstain", ()),
    (
        "d02",
        "the volcano and the glacier of the bees with a bridge",
        "keyword_decoy_padded",
        "abstain",
        (),
    ),
    ("d03", "roast crack acidity suspension arch waggle", "keyword_decoy", "abstain", ()),
)

# Regression guards measured on this suite (see docs/evaluation.md), set below the observed
# values with headroom. They detect regressions; they are not claims of quality.
THRESHOLDS = EvalThresholds(
    min_hit_at_k=0.6,
    min_mrr=0.5,
    min_correct_abstention_rate=0.5,
    max_false_answer_rate=0.5,
    min_answerable_handled_rate=0.4,
    min_citation_validity_rate=1.0,
    min_source_attribution_rate=0.5,
)


def independent_suite() -> EvalSuite:
    """The bounded independent suite."""
    return EvalSuite(
        name=SUITE_NAME,
        version=SUITE_VERSION,
        description=(
            "Independent suite: separate corpus; paraphrases, ambiguity, conflicting evidence "
            "(a correct system surfaces BOTH sources) and keyword decoys. Not tuned to."
        ),
        documents=tuple(EvalDocument(name=n, text=t) for n, t in _DOCS.items()),
        cases=tuple(
            SuiteCase(case_id=i, question=q, category=c, expect=e, judgments=j)  # type: ignore[arg-type]
            for i, q, c, e, j in _CASES
        ),
    )
