import pytest
from pydantic import ValidationError

from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    DocumentMetadata,
    DocumentSource,
    MetadataAttribute,
    SourceKind,
    sha256_hex,
)
from rag_pipeline.domain.primitives import MAX_DOCUMENT_CHARS, derive_chunk_id, derive_document_id
from tests.factories import TEXT, make_chunk, make_document, make_source


class TestHashing:
    def test_sha256_matches_known_vector(self) -> None:
        assert sha256_hex("abc") == (
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

    def test_ids_are_deterministic_and_prefixed(self) -> None:
        h = sha256_hex("x")
        assert derive_document_id("memory://a", h) == derive_document_id("memory://a", h)
        assert derive_document_id("memory://a", h).startswith("doc_")
        assert derive_chunk_id("doc_" + "0" * 32, 0, h).startswith("chk_")

    def test_separator_prevents_field_boundary_collisions(self) -> None:
        h = sha256_hex("x")
        assert derive_chunk_id("doc_" + "0" * 32, 1, h) != derive_chunk_id("doc_" + "0" * 32, 11, h)


class TestDocumentSource:
    @pytest.mark.parametrize(
        ("uri", "kind"),
        [
            ("memory://a.txt", SourceKind.MEMORY),
            ("file:///tmp/a.txt", SourceKind.FILE),
            ("https://example.org/a", SourceKind.WEB),
            ("http://example.org/a", SourceKind.WEB),
        ],
    )
    def test_accepts_scheme_matching_kind(self, uri: str, kind: SourceKind) -> None:
        assert DocumentSource(uri=uri, kind=kind, loader="x").uri == uri

    @pytest.mark.parametrize(
        "uri",
        [
            "no-scheme.txt",
            "memory://has space",
            "memory://new\nline",
            "https://user:secret@example.org/a",
            "http://[::1",
            "",
        ],
    )
    def test_rejects_unsafe_uris(self, uri: str) -> None:
        with pytest.raises(ValidationError):
            DocumentSource(uri=uri, kind=SourceKind.MEMORY, loader="x")

    def test_rejects_scheme_not_matching_kind(self) -> None:
        with pytest.raises(ValidationError, match="not valid for source kind"):
            DocumentSource(uri="https://example.org/a", kind=SourceKind.FILE, loader="x")

    def test_credential_rejection_applies_to_web_kind(self) -> None:
        with pytest.raises(ValidationError, match="credentials"):
            DocumentSource(uri="https://tok@example.org/", kind=SourceKind.WEB, loader="x")

    @pytest.mark.parametrize("loader", ["Bad Loader", "", "1abc", "x" * 65])
    def test_rejects_bad_loader_names(self, loader: str) -> None:
        with pytest.raises(ValidationError):
            DocumentSource(uri="memory://a", kind=SourceKind.MEMORY, loader=loader)

    def test_rejects_bad_media_type(self) -> None:
        with pytest.raises(ValidationError):
            DocumentSource(uri="memory://a", kind=SourceKind.MEMORY, loader="x", media_type="text")

    def test_is_immutable_and_closed(self) -> None:
        source = make_source()
        with pytest.raises(ValidationError):
            source.uri = "memory://other"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            DocumentSource(uri="memory://a", kind=SourceKind.MEMORY, loader="x", extra=1)  # type: ignore[call-arg]


class TestMetadata:
    def test_defaults_are_empty(self) -> None:
        metadata = DocumentMetadata()
        assert metadata.tags == ()
        assert metadata.attribute("missing") is None

    def test_attributes_are_sorted_and_retrievable_with_types_preserved(self) -> None:
        metadata = DocumentMetadata(
            attributes=(
                MetadataAttribute(key="zeta", value=True),
                MetadataAttribute(key="alpha", value=3),
                MetadataAttribute(key="mid", value="s"),
            )
        )
        assert [a.key for a in metadata.attributes] == ["alpha", "mid", "zeta"]
        assert metadata.attribute("zeta") is True
        assert metadata.attribute("alpha") == 3

    def test_rejects_duplicate_attribute_keys_and_tags(self) -> None:
        attr = MetadataAttribute(key="k", value=1)
        with pytest.raises(ValidationError, match="attribute keys must be unique"):
            DocumentMetadata(attributes=(attr, attr))
        with pytest.raises(ValidationError, match="tags must be unique"):
            DocumentMetadata(tags=("a", "a"))

    @pytest.mark.parametrize("value", ["x" * 1025, "nul\x00byte", float("inf"), float("nan")])
    def test_rejects_invalid_attribute_values(self, value: str | float) -> None:
        with pytest.raises(ValidationError):
            MetadataAttribute(key="k", value=value)

    def test_rejects_bad_keys_tags_and_language(self) -> None:
        with pytest.raises(ValidationError):
            MetadataAttribute(key="Bad Key", value=1)
        with pytest.raises(ValidationError):
            DocumentMetadata(tags=("has space",))
        with pytest.raises(ValidationError):
            DocumentMetadata(language="English")

    def test_accepts_language_tags(self) -> None:
        assert DocumentMetadata(language="en-US").language == "en-US"

    def test_enforces_collection_bounds(self) -> None:
        with pytest.raises(ValidationError):
            DocumentMetadata(tags=tuple(f"t{i}" for i in range(33)))
        with pytest.raises(ValidationError):
            DocumentMetadata(
                attributes=tuple(MetadataAttribute(key=f"k{i}", value=i) for i in range(33))
            )

    def test_rejects_blank_title(self) -> None:
        with pytest.raises(ValidationError):
            DocumentMetadata(title="   ")


class TestDocument:
    def test_create_derives_hash_and_id(self) -> None:
        doc = make_document()
        assert doc.content_hash == sha256_hex(TEXT)
        assert doc.document_id == derive_document_id("memory://a.txt", doc.content_hash)

    def test_identity_is_stable_across_instances(self) -> None:
        assert make_document().document_id == make_document().document_id

    def test_identity_changes_with_content_or_source(self) -> None:
        base = make_document()
        assert make_document(content=TEXT + "!").document_id != base.document_id
        assert make_document(uri="memory://b.txt").document_id != base.document_id

    def test_metadata_does_not_affect_identity(self) -> None:
        with_title = make_document(metadata=DocumentMetadata(title="T"))
        assert with_title.document_id == make_document().document_id

    def test_rejects_tampered_hash_or_id(self) -> None:
        good = make_document()
        with pytest.raises(ValidationError, match="content_hash"):
            Document(**{**good.model_dump(), "content_hash": sha256_hex("other")})
        with pytest.raises(ValidationError, match="document_id"):
            Document(**{**good.model_dump(), "document_id": "doc_" + "f" * 32})

    @pytest.mark.parametrize("content", ["", "   \n\t", "a\x00b", "bad\ud800surrogate"])
    def test_rejects_invalid_content(self, content: str) -> None:
        with pytest.raises(ValidationError):
            make_document(content=content)

    def test_rejects_oversized_content(self) -> None:
        with pytest.raises(ValidationError, match="at most"):
            make_document(content="a" * (MAX_DOCUMENT_CHARS + 1))

    def test_round_trips_through_json(self) -> None:
        doc = make_document(metadata=DocumentMetadata(title="T", tags=("x",)))
        assert Document.model_validate_json(doc.model_dump_json()) == doc


class TestChunk:
    def test_from_document_slices_exactly_and_carries_provenance(self) -> None:
        doc = make_document(metadata=DocumentMetadata(title="Greek"))
        chunk = DocumentChunk.from_document(doc, index=2, start=18, end=37)
        assert chunk.text == TEXT[18:37]
        assert (chunk.start_char, chunk.end_char, chunk.index) == (18, 37, 2)
        assert chunk.source_uri == "memory://a.txt"
        assert chunk.title == "Greek"
        assert chunk.document_id == doc.document_id
        assert chunk.matches(doc)

    def test_chunk_ids_are_stable_and_position_sensitive(self) -> None:
        assert make_chunk().chunk_id == make_chunk().chunk_id
        assert make_chunk(index=1).chunk_id != make_chunk(index=0).chunk_id

    @pytest.mark.parametrize(("start", "end"), [(0, 10_000), (10_000, 10_010), (5, 5), (-1, 3)])
    def test_out_of_range_positions_fail_validation(self, start: int, end: int) -> None:
        with pytest.raises(ValidationError):
            DocumentChunk.from_document(make_document(), index=0, start=start, end=end)

    def test_rejects_inverted_positions(self) -> None:
        good = make_chunk()
        with pytest.raises(ValidationError, match="greater than start"):
            DocumentChunk(**{**good.model_dump(), "start_char": 10, "end_char": 5})

    def test_rejects_span_length_mismatch(self) -> None:
        good = make_chunk()
        with pytest.raises(ValidationError, match="span"):
            DocumentChunk(**{**good.model_dump(), "end_char": good.end_char + 1})

    def test_rejects_tampered_hash_and_id(self) -> None:
        good = make_chunk()
        with pytest.raises(ValidationError, match="text_hash"):
            DocumentChunk(**{**good.model_dump(), "text_hash": sha256_hex("x")})
        with pytest.raises(ValidationError, match="chunk_id"):
            DocumentChunk(**{**good.model_dump(), "chunk_id": "chk_" + "a" * 32})

    def test_rejects_negative_index(self) -> None:
        good = make_chunk()
        with pytest.raises(ValidationError):
            DocumentChunk(**{**good.model_dump(), "index": -1})

    def test_matches_detects_other_document(self) -> None:
        assert not make_chunk().matches(make_document(content=TEXT + " extra"))
