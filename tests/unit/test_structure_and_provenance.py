import pytest
from pydantic import ValidationError

from rag_pipeline.domain import (
    BlockKind,
    Citation,
    Document,
    DocumentChunk,
    DocumentMetadata,
    ErrorCode,
    PipelineException,
    StructureSpan,
    sha256_hex,
)
from rag_pipeline.domain.primitives import sha256_bytes_hex
from rag_pipeline.processing.blocks import (
    Block,
    assemble_blocks,
    merge_metadata,
    structure_from_text,
)
from tests.factories import make_result, make_source

MARKDOWN = (
    "# Title\n\nIntro text.\n\n## Part A\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
    "```py\nx = 1\n\ny = 2\n```\n\n### Deep\nBody right after heading.\n\n# Next\n\nEnd."
)


def slices(content: str, spans: tuple[StructureSpan, ...]) -> list[tuple[BlockKind, str]]:
    return [(s.kind, content[s.start_char : s.end_char]) for s in spans]


class TestStructureFromText:
    def test_markdown_blocks_and_exact_offsets(self) -> None:
        spans = structure_from_text(MARKDOWN, markdown=True)
        assert slices(MARKDOWN, spans) == [
            (BlockKind.HEADING, "# Title"),
            (BlockKind.PARAGRAPH, "Intro text."),
            (BlockKind.HEADING, "## Part A"),
            (BlockKind.LIST, "- one\n- two"),
            (BlockKind.TABLE, "| a | b |\n|---|---|\n| 1 | 2 |"),
            (BlockKind.CODE, "```py\nx = 1\n\ny = 2\n```"),
            (BlockKind.HEADING, "### Deep"),
            (BlockKind.PARAGRAPH, "Body right after heading."),
            (BlockKind.HEADING, "# Next"),
            (BlockKind.PARAGRAPH, "End."),
        ]

    def test_heading_paths_follow_levels(self) -> None:
        spans = structure_from_text(MARKDOWN, markdown=True)
        paths = [s.heading_path for s in spans]
        assert paths[0] == ("Title",)
        assert paths[3] == ("Title", "Part A")
        assert paths[6] == ("Title", "Part A", "Deep")
        assert paths[7] == ("Title", "Part A", "Deep")
        assert paths[8] == ("Next",)  # a new H1 resets the stack
        assert [s.level for s in spans if s.kind is BlockKind.HEADING] == [1, 2, 3, 1]

    def test_unclosed_code_fence_runs_to_end(self) -> None:
        text = "intro\n\n```\ncode\n\nmore"
        spans = structure_from_text(text, markdown=True)
        assert slices(text, spans)[-1] == (BlockKind.CODE, "```\ncode\n\nmore")

    def test_hash_without_space_is_not_a_heading(self) -> None:
        spans = structure_from_text("#hashtag line", markdown=True)
        assert [s.kind for s in spans] == [BlockKind.PARAGRAPH]

    def test_plain_text_only_yields_paragraphs(self) -> None:
        text = "# not a heading\n- not a list\n\nsecond"
        spans = structure_from_text(text, markdown=False)
        assert slices(text, spans) == [
            (BlockKind.PARAGRAPH, "# not a heading\n- not a list"),
            (BlockKind.PARAGRAPH, "second"),
        ]
        assert all(s.heading_path == () for s in spans)

    def test_paragraph_stops_at_heading_and_fence(self) -> None:
        text = "para line\n# H\n```\nc\n```"
        kinds = [s.kind for s in structure_from_text(text, markdown=True)]
        assert kinds == [BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.CODE]

    def test_numbered_list_is_a_list(self) -> None:
        spans = structure_from_text("1. first\n2. second", markdown=True)
        assert [s.kind for s in spans] == [BlockKind.LIST]


class TestAssembleBlocks:
    def test_offsets_are_exact_and_blocks_separated_by_blank_line(self) -> None:
        blocks = [
            Block(BlockKind.HEADING, "Intro", level=1),
            Block(BlockKind.PARAGRAPH, "  first  \r\n second  ", page=1),
            Block(BlockKind.PARAGRAPH, "", page=1),
            Block(BlockKind.PARAGRAPH, "café", page=2),
        ]
        result = assemble_blocks(blocks, max_chars=1000, source_uri="memory://x")
        assert result.content == "Intro\n\nfirst\n second\n\ncafé"
        assert [(s.kind, result.content[s.start_char : s.end_char]) for s in result.structure] == [
            (BlockKind.HEADING, "Intro"),
            (BlockKind.PARAGRAPH, "first\n second"),
            (BlockKind.PARAGRAPH, "café"),
        ]
        assert [s.page for s in result.structure] == [None, 1, 2]
        assert result.structure[1].heading_path == ("Intro",)

    def test_counts_removed_controls(self) -> None:
        result = assemble_blocks(
            [Block(BlockKind.PARAGRAPH, "a\x00b"), Block(BlockKind.PARAGRAPH, "c\x1bd")],
            max_chars=100,
            source_uri="memory://x",
        )
        assert (result.content, result.controls_removed) == ("ab\n\ncd", 2)

    def test_limit_is_enforced_without_truncation(self) -> None:
        with pytest.raises(PipelineException) as info:
            assemble_blocks(
                [Block(BlockKind.PARAGRAPH, "x" * 11)], max_chars=10, source_uri="memory://x"
            )
        assert info.value.error.code is ErrorCode.LIMIT_EXCEEDED

    def test_all_empty_blocks_give_empty_content(self) -> None:
        result = assemble_blocks(
            [Block(BlockKind.PARAGRAPH, "  \n ")], max_chars=10, source_uri="memory://x"
        )
        assert (result.content, result.structure) == ("", ())

    def test_deep_heading_path_is_bounded(self) -> None:
        blocks = [Block(BlockKind.HEADING, f"h{i}", level=min(i + 1, 6)) for i in range(8)]
        result = assemble_blocks(blocks, max_chars=1000, source_uri="memory://x")
        assert all(len(s.heading_path) <= 6 for s in result.structure)


class TestMergeMetadata:
    def test_sanitises_and_merges(self) -> None:
        base = DocumentMetadata(title="from loader")
        merged = merge_metadata(
            base,
            title="  Real\x00 Title ",
            author="A" * 400,
            language="en-US",
            attributes={"page_count": 3},
        )
        assert merged.title == "Real Title"
        assert merged.author == "A" * 256
        assert merged.language == "en-US"
        assert merged.attribute("page_count") == 3

    def test_falls_back_to_base_for_missing_or_invalid_values(self) -> None:
        base = DocumentMetadata(title="base", language="de")
        merged = merge_metadata(base, title=None, language="not a language!")
        assert (merged.title, merged.language) == ("base", "de")


class TestStructureModels:
    def test_span_requires_positive_extent_and_bounded_path(self) -> None:
        with pytest.raises(ValidationError, match="greater than start"):
            StructureSpan(kind=BlockKind.PARAGRAPH, start_char=3, end_char=3)
        with pytest.raises(ValidationError):
            StructureSpan(
                kind=BlockKind.HEADING, start_char=0, end_char=1, heading_path=tuple("abcdefg")
            )
        with pytest.raises(ValidationError):
            StructureSpan(kind=BlockKind.PARAGRAPH, start_char=0, end_char=1, page=0)

    def test_document_rejects_overlapping_unsorted_or_out_of_range_structure(self) -> None:
        def build(*spans: tuple[int, int]) -> Document:
            return Document.create(
                source=make_source(),
                content="abcdefghij",
                structure=tuple(
                    StructureSpan(kind=BlockKind.PARAGRAPH, start_char=s, end_char=e)
                    for s, e in spans
                ),
            )

        build((0, 3), (3, 6))
        with pytest.raises(ValidationError, match="non-overlapping"):
            build((0, 5), (4, 8))
        with pytest.raises(ValidationError, match="non-overlapping"):
            build((5, 8), (0, 3))
        with pytest.raises(ValidationError, match="within content"):
            build((0, 11))

    def test_warnings_are_bounded(self) -> None:
        with pytest.raises(ValidationError):
            Document.create(source=make_source(), content="x", warnings=("w",) * 101)


def paged_document() -> Document:
    content = "Heading\n\nPage one text\n\nPage two text\n\nPage three"
    spans = (
        StructureSpan(kind=BlockKind.HEADING, start_char=0, end_char=7, heading_path=("Heading",)),
        StructureSpan(
            kind=BlockKind.PARAGRAPH, start_char=9, end_char=22, page=1, heading_path=("Heading",)
        ),
        StructureSpan(
            kind=BlockKind.PARAGRAPH, start_char=24, end_char=37, page=2, heading_path=("Heading",)
        ),
        StructureSpan(
            kind=BlockKind.PARAGRAPH, start_char=39, end_char=49, page=3, heading_path=("Other",)
        ),
    )
    return Document.create(source=make_source(), content=content, structure=spans)


class TestLocateAndChunkProvenance:
    def test_locate_reports_page_range_and_section(self) -> None:
        doc = paged_document()
        assert doc.locate(9, 22) == (1, 1, ("Heading",))
        assert doc.locate(10, 30) == (1, 2, ("Heading",))
        assert doc.locate(9, 49) == (1, 3, ("Heading",))
        assert doc.locate(39, 49) == (3, 3, ("Other",))

    def test_locate_between_spans_uses_following_span(self) -> None:
        doc = paged_document()
        assert doc.locate(22, 26)[2] == ("Heading",)
        assert doc.locate(0, 7) == (None, None, ("Heading",))

    def test_locate_without_structure(self) -> None:
        doc = Document.create(source=make_source(), content="plain")
        assert doc.locate(0, 5) == (None, None, ())

    def test_chunk_inherits_pages_and_section(self) -> None:
        doc = paged_document()
        chunk = DocumentChunk.from_document(doc, index=0, start=9, end=37)
        assert (chunk.page_start, chunk.page_end, chunk.section) == (1, 2, ("Heading",))
        assert chunk.matches(doc)

    def test_chunk_page_fields_are_validated(self) -> None:
        good = DocumentChunk.from_document(paged_document(), index=0, start=9, end=22)
        with pytest.raises(ValidationError, match="set together"):
            DocumentChunk.model_validate({**good.model_dump(), "page_end": None})
        with pytest.raises(ValidationError, match="must not precede"):
            DocumentChunk.model_validate({**good.model_dump(), "page_start": 5, "page_end": 2})

    def test_citation_carries_page_and_section(self) -> None:
        chunk = DocumentChunk.from_document(paged_document(), index=0, start=9, end=37)
        citation = Citation.from_result(make_result(chunk), label=1)
        assert (citation.page_start, citation.page_end, citation.section) == (
            1,
            2,
            ("Heading",),
        )


class TestHashSemantics:
    """content_hash is the hash of canonical text; source_hash is the hash of the raw bytes."""

    def test_source_hash_is_separate_and_not_part_of_identity(self) -> None:
        a = Document.create(
            source=make_source(), content="same", source_hash=sha256_bytes_hex(b"A")
        )
        b = Document.create(
            source=make_source(), content="same", source_hash=sha256_bytes_hex(b"B")
        )
        assert a.document_id == b.document_id
        assert a.source_hash != b.source_hash
        assert a.content_hash == sha256_hex("same")

    def test_bytes_and_text_hashes_agree_only_for_the_same_input(self) -> None:
        assert sha256_bytes_hex(b"abc") == sha256_hex("abc")
        assert sha256_bytes_hex(b"a\r\nb") != sha256_hex("a\nb")

    def test_source_hash_must_look_like_a_hash(self) -> None:
        with pytest.raises(ValidationError):
            Document.create(source=make_source(), content="x", source_hash="not-a-hash")
