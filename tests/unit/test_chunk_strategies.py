import itertools
import random
import re

import pytest

from rag_pipeline.chunking import (
    FixedSizeChunker,
    HeadingAwareChunker,
    ParagraphChunker,
    SentenceChunker,
    TextChunker,
)
from rag_pipeline.chunking.segments import (
    pack,
    paragraph_spans,
    refine,
    sentence_spans,
    window_spans,
)
from rag_pipeline.domain import Document, DocumentChunk, ErrorCode, PipelineException
from rag_pipeline.processing import MarkdownParser, PlainTextParser
from rag_pipeline.processing.formats import MARKDOWN, TEXT
from tests.factories import make_document, make_source
from tests.unit.test_formats_and_text_parsers import raw

PROSE = (
    "The first paragraph has two sentences. It ends here.\n\n"
    "A second paragraph follows! Does it ask a question? Yes it does.\n\n"
    "Third and final paragraph, short."
)


def parse_text(text: str) -> Document:
    return PlainTextParser().parse(raw(text.encode(), TEXT))


def parse_md(text: str) -> Document:
    return MarkdownParser().parse(raw(text.encode(), MARKDOWN, "file:///x.md"))


def assert_exact_and_complete(
    document: Document, chunks: list[DocumentChunk], max_chars: int
) -> None:
    """Every chunk is an exact canonical slice, ordered, bounded, and nothing is dropped."""
    assert [c.index for c in chunks] == list(range(len(chunks)))
    covered = [False] * len(document.content)
    for chunk in chunks:
        assert chunk.matches(document)
        assert document.content[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.document_id == document.document_id
        assert chunk.source_uri == document.source.uri
        assert len(chunk.text) <= max_chars
        for position in range(chunk.start_char, chunk.end_char):
            covered[position] = True
    for position, char in enumerate(document.content):
        assert covered[position] or char.isspace(), f"dropped {char!r} at {position}"
    starts = [c.start_char for c in chunks]
    assert starts == sorted(starts)


class TestSegments:
    def test_paragraph_spans(self) -> None:
        text = "one\ntwo\n\n  three  \n \n\nfour"
        assert [text[a:b] for a, b in paragraph_spans(text, 0, len(text))] == [
            "one\ntwo",
            "three",
            "four",
        ]

    def test_paragraph_spans_respect_range(self) -> None:
        text = "aaa\n\nbbb\n\nccc"
        assert paragraph_spans(text, 5, 9) == [(5, 8)]
        assert paragraph_spans("   ", 0, 3) == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
            ("Use e.g. the first one. Then stop.", ["Use e.g. the first one.", "Then stop."]),
            ('He said "Stop." Then left.', ['He said "Stop."', "Then left."]),
            ("版本一。版本二！版本三？", ["版本一。", "版本二！", "版本三？"]),
            ("Wait... what? Fine.", ["Wait... what?", "Fine."]),
            ("no terminator at all", ["no terminator at all"]),
            ("Line one\n\nLine two without period", ["Line one", "Line two without period"]),
            ("3.14 is pi. Next.", ["3.14 is pi.", "Next."]),
        ],
    )
    def test_sentence_spans(self, text: str, expected: list[str]) -> None:
        assert [text[a:b] for a, b in sentence_spans(text, 0, len(text))] == expected

    @pytest.mark.parametrize("text", ["Ends with period.   ", "Ends here。", "One. Two.\n\n"])
    def test_trailing_terminators_and_whitespace_yield_no_empty_sentence(self, text: str) -> None:
        spans = sentence_spans(text, 0, len(text))
        assert spans
        assert all(text[a:b].strip() == text[a:b] and text[a:b] for a, b in spans)

    def test_leading_blank_lines_do_not_create_empty_units(self) -> None:
        text = "\n\n  \n\nFirst. Second.\n\n\n\nThird"
        assert [text[a:b] for a, b in paragraph_spans(text, 0, len(text))] == [
            "First. Second.",
            "Third",
        ]
        assert [text[a:b] for a, b in sentence_spans(text, 0, len(text))] == [
            "First.",
            "Second.",
            "Third",
        ]

    def test_windows_never_end_in_whitespace(self) -> None:
        text = "aaaa    bbbb cccc"
        spans = window_spans(text, 0, len(text), size=6, overlap=0)
        assert spans
        assert all(not text[b - 1].isspace() and not text[a].isspace() for a, b in spans)

    def test_window_spans_prefer_whitespace_and_cover_everything(self) -> None:
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        spans = window_spans(text, 0, len(text), size=20, overlap=6)
        assert all(b - a <= 20 for a, b in spans)
        assert all(not text[a].isspace() and not text[b - 1].isspace() for a, b in spans)
        assert "".join(text[a:b] for a, b in spans).replace(" ", "")  # non-empty
        words = set(text.split())
        seen = {w for a, b in spans for w in text[a:b].split()}
        assert words <= seen  # no word is lost (soft cuts at whitespace)

    def test_window_spans_hard_split_a_token_longer_than_the_window(self) -> None:
        text = "x" * 50
        spans = window_spans(text, 0, 50, size=20, overlap=5)
        assert spans[0] == (0, 20)
        assert spans[-1][1] == 50
        assert all(b - a <= 20 for a, b in spans)
        assert all(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))  # overlap

    def test_window_spans_zero_overlap_and_progress(self) -> None:
        text = "ab cd ef gh ij kl"
        spans = window_spans(text, 0, len(text), size=5, overlap=0)
        assert [text[a:b] for a, b in spans] == ["ab cd", "ef gh", "ij kl"]

    def test_refine_splits_oversize_units_hierarchically(self) -> None:
        text = "Short one. " + "Long sentence " * 6 + "end. Tail."
        units = [(0, len(text))]
        refined = list(refine(text, units, max_chars=30, overlap=5))
        assert all(b - a <= 30 for a, b in refined)
        assert text[refined[0][0] : refined[0][1]] == "Short one."
        assert text[refined[-1][0] : refined[-1][1]] == "Tail."

    def test_refine_keeps_fitting_units(self) -> None:
        assert list(refine("abc def", [(0, 3), (4, 7)], max_chars=10, overlap=0)) == [
            (0, 3),
            (4, 7),
        ]

    def test_pack_merges_and_overlaps_whole_units(self) -> None:
        units = [(0, 10), (12, 22), (24, 34), (36, 46)]
        assert pack(units, max_chars=25, overlap_chars=0) == [(0, 22), (24, 46)]
        assert pack(units, max_chars=25, overlap_chars=12) == [(0, 22), (12, 34), (24, 46)]

    def test_pack_always_advances_and_never_emits_a_subset(self) -> None:
        units = [(0, 10), (11, 21), (22, 60), (61, 70)]
        packed = pack(units, max_chars=40, overlap_chars=39)
        assert packed[-1][1] == 70
        for earlier, later in itertools.pairwise(packed):
            assert later[1] > earlier[1] and later[0] > earlier[0]

    def test_pack_single_and_empty(self) -> None:
        assert pack([], max_chars=10, overlap_chars=0) == []
        assert pack([(3, 8)], max_chars=10, overlap_chars=5) == [(3, 8)]


class TestStrategies:
    def test_paragraph_chunker_packs_whole_paragraphs(self) -> None:
        doc = parse_text(PROSE)
        chunks = ParagraphChunker(max_chars=120).chunk(doc)
        assert_exact_and_complete(doc, chunks, 120)
        paragraphs = PROSE.split("\n\n")
        assert chunks[0].text == "\n\n".join(paragraphs[:2])
        assert chunks[-1].text == paragraphs[2]

    def test_paragraph_chunker_overlaps_whole_paragraphs(self) -> None:
        paragraphs = ["alpha one", "beta two", "gamma three", "delta four"]
        doc = parse_text("\n\n".join(paragraphs))
        chunks = ParagraphChunker(max_chars=30, overlap_chars=12).chunk(doc)
        assert [c.text for c in chunks] == [
            "alpha one\n\nbeta two",
            "beta two\n\ngamma three",
            "gamma three\n\ndelta four",
        ]
        assert_exact_and_complete(doc, chunks, 30)

    def test_sentence_chunker_packs_sentences_and_respects_boundaries(self) -> None:
        doc = parse_text(PROSE)
        chunks = SentenceChunker(max_chars=70).chunk(doc)
        assert_exact_and_complete(doc, chunks, 70)
        for chunk in chunks:
            assert chunk.text[0].isupper()
            assert re.search(r"[.!?]$", chunk.text)

    def test_oversize_paragraph_falls_back_to_sentences_then_windows(self) -> None:
        giant_sentence = "word " * 30  # no terminator: forces window splitting
        text = "Opening sentence here. Second sentence here.\n\n" + giant_sentence.strip()
        doc = parse_text(text)
        chunks = ParagraphChunker(max_chars=40, overlap_chars=8).chunk(doc)
        assert_exact_and_complete(doc, chunks, 40)
        assert len(chunks) > 4

    def test_single_unsplittable_token_longer_than_limit_is_windowed_not_truncated(self) -> None:
        doc = parse_text("start " + "z" * 95 + " end")
        chunks = SentenceChunker(max_chars=30, overlap_chars=4).chunk(doc)
        assert_exact_and_complete(doc, chunks, 30)
        assert "".join(c.text for c in chunks).count("z") >= 95

    def test_heading_aware_never_crosses_headings_and_sets_sections(self) -> None:
        doc = parse_md(
            "# Guide\n\nIntro text.\n\n## Install\n\nStep one.\n\nStep two.\n\n"
            "## Use\n\nRun it.\n\n### Flags\n\nUse -v for more output."
        )
        chunks = HeadingAwareChunker(max_chars=500).chunk(doc)
        assert_exact_and_complete(doc, chunks, 500)
        assert [c.section for c in chunks] == [
            ("Guide",),
            ("Guide", "Install"),
            ("Guide", "Use"),
            ("Guide", "Use", "Flags"),
        ]
        for chunk in chunks:
            inner = chunk.text.split("\n")[1:]
            assert not any(line.startswith("#") for line in inner)

    def test_heading_aware_merges_heading_only_sections_forward_and_keeps_preface(self) -> None:
        doc = parse_md("Preface text.\n\n# A\n## B\n\nBody of B.\n\n# C\n\nBody of C.")
        chunks = HeadingAwareChunker(max_chars=500).chunk(doc)
        assert [c.text for c in chunks] == [
            "Preface text.",
            "# A\n## B\n\nBody of B.",
            "# C\n\nBody of C.",
        ]
        assert chunks[1].section == ("A",)

    def test_heading_aware_overlaps_only_within_a_section(self) -> None:
        doc = parse_md("# T\n\npara one is here\n\npara two is here\n\n# U\n\nother section text")
        chunks = HeadingAwareChunker(max_chars=30, overlap_chars=25).chunk(doc)
        assert_exact_and_complete(doc, chunks, 30)
        u_chunks = [c for c in chunks if c.section == ("U",)]
        assert u_chunks and all(c.start_char >= doc.content.index("# U") for c in u_chunks)

    def test_heading_aware_without_headings_matches_paragraph_chunker(self) -> None:
        doc = parse_text(PROSE)
        assert HeadingAwareChunker(max_chars=100).chunk(doc) == ParagraphChunker(
            max_chars=100
        ).chunk(doc)

    def test_heading_aware_works_for_a_heading_at_offset_zero(self) -> None:
        doc = parse_md("# Only\n\nbody")
        (chunk,) = HeadingAwareChunker(max_chars=100).chunk(doc)
        assert chunk.text == "# Only\n\nbody"

    def test_chunk_ids_are_deterministic_and_position_based(self) -> None:
        doc = parse_text(PROSE)
        first = ParagraphChunker(max_chars=60).chunk(doc)
        second = ParagraphChunker(max_chars=60).chunk(doc)
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
        assert len({c.chunk_id for c in first}) == len(first)
        other = ParagraphChunker(max_chars=100).chunk(doc)
        assert [c.chunk_id for c in other] != [c.chunk_id for c in first]

    @pytest.mark.parametrize(
        "chunker_type", [ParagraphChunker, SentenceChunker, HeadingAwareChunker]
    )
    @pytest.mark.parametrize(("size", "overlap"), [(25, 0), (40, 10), (80, 30), (200, 50)])
    def test_invariants_hold_on_generated_multilingual_text(
        self, chunker_type: type[ParagraphChunker], size: int, overlap: int
    ) -> None:
        rng = random.Random(size * 1000 + overlap)  # noqa: S311 - deterministic test data
        words = ["alpha", "Привет", "世界。", "end.", "wait?", "naïve", "a", "x" * 40, "café"]
        parts: list[str] = []
        for _ in range(40):
            paragraph = " ".join(rng.choice(words) for _ in range(rng.randint(1, 25)))
            parts.append(("## Heading\n" if rng.random() < 0.2 else "") + paragraph)
        doc = parse_md("\n\n".join(parts))
        chunks = chunker_type(max_chars=size, overlap_chars=overlap).chunk(doc)
        assert_exact_and_complete(doc, chunks, size)

    def test_max_chunks_is_an_error_not_a_truncation(self) -> None:
        doc = parse_text("\n\n".join(f"paragraph number {i}" for i in range(10)))
        chunker = ParagraphChunker(max_chars=20, max_chunks=5)
        with pytest.raises(PipelineException) as info:
            chunker.chunk(doc)
        assert info.value.error.code is ErrorCode.LIMIT_EXCEEDED
        assert info.value.error.document_id == doc.document_id
        assert len(ParagraphChunker(max_chars=20, max_chunks=10).chunk(doc)) == 10

    def test_fixed_chunker_max_chunks_boundary(self) -> None:
        doc = make_document(content="a" * 100)
        assert len(FixedSizeChunker(chunk_size=10, overlap=0, max_chunks=10).chunk(doc)) == 10
        with pytest.raises(PipelineException) as info:
            FixedSizeChunker(chunk_size=10, overlap=0, max_chunks=9).chunk(doc)
        assert info.value.error.code is ErrorCode.LIMIT_EXCEEDED

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_chars": 0},
            {"max_chars": 100_001},
            {"max_chars": 10, "overlap_chars": 10},
            {"max_chars": 10, "overlap_chars": -1},
            {"max_chars": 10, "max_chunks": 0},
        ],
    )
    def test_constructor_validation(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="must"):
            ParagraphChunker(**kwargs)

    def test_fixed_chunker_rejects_bad_max_chunks(self) -> None:
        with pytest.raises(ValueError, match="max_chunks"):
            FixedSizeChunker(chunk_size=10, overlap=0, max_chunks=0)

    def test_all_strategies_satisfy_the_protocol(self) -> None:
        for chunker in (
            FixedSizeChunker(chunk_size=10, overlap=1),
            ParagraphChunker(max_chars=10),
            SentenceChunker(max_chars=10),
            HeadingAwareChunker(max_chars=10),
        ):
            assert isinstance(chunker, TextChunker)

    def test_unstructured_documents_from_phase1_still_chunk(self) -> None:
        doc = Document.create(source=make_source(), content="Plain. Content here.\n\nMore.")
        assert len(ParagraphChunker(max_chars=50).chunk(doc)) == 1
