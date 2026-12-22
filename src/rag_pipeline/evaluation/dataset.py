"""A small, original, synthetic evaluation dataset with graded chunk-level judgments.

The corpus is deliberately tiny and hand-written. Results on it say whether the *machinery*
(indexing, filtering, ranking, fusion, metrics) behaves correctly. They say nothing about how a
real semantic embedding model performs on real documents. Paraphrase queries are included
precisely because lexical methods are expected to struggle with them.
"""

from typing import Annotated

from pydantic import Field

from rag_pipeline.domain.primitives import DomainModel


class EvalDocument(DomainModel):
    """A corpus document; ``name`` becomes the source URI ``memory://<name>``."""

    name: str
    text: str


class Judgment(DomainModel):
    """A relevant chunk: a chunk of ``document`` whose text contains ``marker``.

    ``gain`` is the graded relevance (3 = answers the query directly, 1 = related).
    """

    document: str
    marker: str
    gain: Annotated[int, Field(ge=1, le=3)] = 3


class EvalQuery(DomainModel):
    """A query with its judgments. An empty ``judgments`` tuple marks a negative control."""

    query_id: str
    text: str
    kind: str  # "exact", "paraphrase", "multi" or "negative"
    judgments: tuple[Judgment, ...] = ()

    @property
    def negative(self) -> bool:
        """Whether no chunk in the corpus is relevant."""
        return not self.judgments


class EvalDataset(DomainModel):
    """Corpus plus queries."""

    documents: tuple[EvalDocument, ...]
    queries: tuple[EvalQuery, ...]


_DOCS: dict[str, str] = {
    "astronomy_tides.txt": (
        "Ocean tides are caused mainly by the gravitational pull of the moon on the oceans.\n\n"
        "Spring tides occur when the sun, moon and earth line up, which gives the largest "
        "difference between high and low water.\n\n"
        "Neap tides occur at the quarter moon, when the sun and moon pull at right angles and "
        "the tidal range is smallest."
    ),
    "astronomy_mars.txt": (
        "Mars has a thin atmosphere made mostly of carbon dioxide, so liquid water cannot "
        "remain stable on its surface.\n\n"
        "Global dust storms can cover the planet for weeks and reduce the sunlight that reaches "
        "solar powered rovers.\n\n"
        "Rovers use wheels, cameras and drills to study rocks for signs of ancient lakes."
    ),
    "cooking_sourdough.txt": (
        "A sourdough starter is a culture of wild yeast and bacteria kept alive by regular "
        "feeding with flour and water.\n\n"
        "After feeding, leave the starter at room temperature for twelve hours until it is "
        "bubbly and has doubled in volume.\n\n"
        "A layer of grey liquid called hooch means the starter is hungry and needs feeding."
    ),
    "cooking_sourdough_notes.txt": (
        "A sourdough starter is a culture of wild yeast and bacteria kept alive by regular "
        "feeding with flour and water.\n\n"
        "Bakers often keep a spare jar of starter in the refrigerator and feed it once a week.\n\n"
        "A high hydration dough uses more water than flour by weight and gives an open crumb."
    ),
    "cooking_risotto.txt": (
        "Risotto is made with short grain arborio rice that releases starch as it cooks.\n\n"
        "Toast the rice in butter for two minutes, then add hot stock one ladle at a time, "
        "stirring until each addition is absorbed.\n\n"
        "Finish the risotto off the heat with cheese and a knob of butter for a creamy texture."
    ),
    "network_dns.txt": (
        "The domain name system translates names such as example.org into numeric addresses.\n\n"
        "A recursive resolver asks the root servers, then the top level domain servers, then "
        "the authoritative server until it finds the address.\n\n"
        "Each answer carries a time to live value that tells caches how long they may reuse it."
    ),
    "network_tls.txt": (
        "A transport layer security handshake lets a client and server agree on keys before "
        "any application data is sent.\n\n"
        "The server presents a certificate signed by a certificate authority so that the client "
        "can verify the identity of the server.\n\n"
        "Session resumption lets a returning client skip most of the handshake and connect faster."
    ),
    "garden_composting.txt": (
        "Good compost needs a balance of green materials such as kitchen scraps and brown "
        "materials such as dry leaves.\n\n"
        "Turn the pile every two weeks to add air, and keep it as damp as a wrung out sponge.\n\n"
        "Finished compost smells earthy and can be spread around vegetable beds in spring."
    ),
    "garden_pruning.txt": (
        "Prune roses in late winter while the plants are dormant and before new buds swell.\n\n"
        "Make each cut at a slant just above an outward facing bud so that water runs off.\n\n"
        "Remove dead, diseased and crossing stems first, then shape the remaining branches."
    ),
    "health_sleep.txt": (
        "Sleep moves through repeating cycles of about ninety minutes that include light sleep, "
        "deep sleep and rapid eye movement sleep.\n\n"
        "Caffeine has a half life of around five hours, so an afternoon coffee can still affect "
        "sleep at night.\n\n"
        "A regular bedtime and a dark, cool room help the body keep a steady sleep rhythm."
    ),
    "finance_compound.txt": (
        "Compound interest means that interest is earned on both the original amount and the "
        "interest already added.\n\n"
        "The rule of seventy two estimates how long money takes to double: divide seventy two "
        "by the annual interest rate.\n\n"
        "Starting to save early matters because the growth builds on itself over many years."
    ),
    "history_printing.txt": (
        "Movable type printing used small metal letters that could be arranged into a page, "
        "inked and pressed onto paper.\n\n"
        "Because the letters were reusable, printers could produce many copies of a book far "
        "faster than scribes copying by hand.\n\n"
        "Cheaper books helped literacy spread and made it easier to share new ideas."
    ),
}

_Q = EvalQuery
_J = Judgment
_QUERIES: tuple[EvalQuery, ...] = (
    _Q(
        query_id="q01",
        text="what causes spring tides",
        kind="exact",
        judgments=(
            _J(document="astronomy_tides.txt", marker="spring tides occur"),
            _J(document="astronomy_tides.txt", marker="gravitational pull", gain=1),
        ),
    ),
    _Q(
        query_id="q02",
        text="why do dust storms matter for rovers on Mars",
        kind="exact",
        judgments=(_J(document="astronomy_mars.txt", marker="dust storms"),),
    ),
    _Q(
        query_id="q03",
        text="how long should a sourdough starter sit at room temperature",
        kind="exact",
        judgments=(_J(document="cooking_sourdough.txt", marker="twelve hours"),),
    ),
    _Q(
        query_id="q04",
        text="what does hooch on a starter mean",
        kind="exact",
        judgments=(_J(document="cooking_sourdough.txt", marker="hooch"),),
    ),
    _Q(
        query_id="q05",
        text="which rice is used for risotto and how is stock added",
        kind="exact",
        judgments=(
            _J(document="cooking_risotto.txt", marker="arborio"),
            _J(document="cooking_risotto.txt", marker="one ladle at a time"),
        ),
    ),
    _Q(
        query_id="q06",
        text="what does a recursive resolver do",
        kind="exact",
        judgments=(_J(document="network_dns.txt", marker="recursive resolver"),),
    ),
    _Q(
        query_id="q07",
        text="what is a time to live value in dns answers",
        kind="exact",
        judgments=(_J(document="network_dns.txt", marker="time to live"),),
    ),
    _Q(
        query_id="q08",
        text="why does the server present a certificate in the handshake",
        kind="exact",
        judgments=(
            _J(document="network_tls.txt", marker="certificate authority"),
            _J(document="network_tls.txt", marker="handshake lets", gain=1),
        ),
    ),
    _Q(
        query_id="q09",
        text="what is the ratio of green and brown materials in compost",
        kind="exact",
        judgments=(_J(document="garden_composting.txt", marker="green materials"),),
    ),
    _Q(
        query_id="q10",
        text="when should roses be pruned and where do I cut",
        kind="exact",
        judgments=(
            _J(document="garden_pruning.txt", marker="late winter"),
            _J(document="garden_pruning.txt", marker="outward facing bud"),
        ),
    ),
    _Q(
        query_id="q11",
        text="how long does caffeine stay active and affect sleep",
        kind="exact",
        judgments=(_J(document="health_sleep.txt", marker="half life"),),
    ),
    _Q(
        query_id="q12",
        text="how does the rule of seventy two estimate doubling time",
        kind="exact",
        judgments=(_J(document="finance_compound.txt", marker="rule of seventy two"),),
    ),
    _Q(
        query_id="q13",
        text="how did movable type make books cheaper than copying by hand",
        kind="exact",
        judgments=(_J(document="history_printing.txt", marker="reusable"),),
    ),
    # Paraphrases: little shared vocabulary, so lexical methods are expected to do worse.
    _Q(
        query_id="p01",
        text="why is the sea highest when the sun and moon are aligned",
        kind="paraphrase",
        judgments=(_J(document="astronomy_tides.txt", marker="spring tides occur"),),
    ),
    _Q(
        query_id="p02",
        text="how can a browser be sure it is talking to the right website",
        kind="paraphrase",
        judgments=(_J(document="network_tls.txt", marker="certificate authority"),),
    ),
    _Q(
        query_id="p03",
        text="keeping bread yeast alive between bakes",
        kind="paraphrase",
        judgments=(
            _J(document="cooking_sourdough.txt", marker="wild yeast"),
            _J(document="cooking_sourdough_notes.txt", marker="wild yeast", gain=2),
        ),
    ),
    _Q(
        query_id="p04",
        text="trimming rose bushes at the right season",
        kind="paraphrase",
        judgments=(_J(document="garden_pruning.txt", marker="late winter"),),
    ),
    # Multi-document: two documents are relevant.
    _Q(
        query_id="m01",
        text="starter feeding schedule and storage in the refrigerator",
        kind="multi",
        judgments=(
            _J(document="cooking_sourdough.txt", marker="regular feeding", gain=2),
            _J(document="cooking_sourdough_notes.txt", marker="refrigerator"),
        ),
    ),
    # Negative controls: nothing in the corpus answers these.
    _Q(query_id="n01", text="quantum chromodynamics lattice simulation", kind="negative"),
    _Q(query_id="n02", text="football transfer window rules", kind="negative"),
    _Q(query_id="n03", text="kubernetes ingress annotations", kind="negative"),
    _Q(query_id="n04", text="what is the capital of australia", kind="negative"),
)


def default_dataset() -> EvalDataset:
    """The built-in synthetic dataset."""
    return EvalDataset(
        documents=tuple(EvalDocument(name=n, text=t) for n, t in _DOCS.items()),
        queries=_QUERIES,
    )
