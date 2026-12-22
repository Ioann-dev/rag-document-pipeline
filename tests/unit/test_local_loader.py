import os
import stat
import sys
from pathlib import Path

import pytest

from rag_pipeline.domain import ErrorCode, PipelineException
from rag_pipeline.ingestion import DocumentLoader, LocalFileLoader, local
from rag_pipeline.ingestion.local import sensitive_reason
from tests.builders import make_docx, make_pdf

MAX = 10_000


@pytest.fixture
def root(tmp_path: Path) -> Path:
    base = tmp_path / "corpus"
    base.mkdir()
    return base


def loader(root: Path, **kwargs: int) -> LocalFileLoader:
    options = {"max_bytes": MAX} | kwargs
    return LocalFileLoader(root, **options)


def code_of(info: pytest.ExceptionInfo[PipelineException]) -> ErrorCode:
    return info.value.error.code


class TestLoad:
    async def test_loads_text_with_root_relative_provenance(self, root: Path) -> None:
        (root / "docs").mkdir()
        (root / "docs" / "a b.txt").write_text("hello world")
        raw = await loader(root).load("docs/a b.txt")
        assert raw.data == b"hello world"
        assert raw.source.uri == "file:///docs/a%20b.txt"
        assert raw.source.media_type == "text/plain"
        assert raw.source.kind.value == "file"
        assert raw.source.loader == "local-file-loader"
        assert raw.metadata.attribute("file_name") == "a b.txt"
        assert raw.metadata.attribute("file_size") == 11
        assert str(root) not in raw.source.uri
        assert str(root) not in raw.model_dump_json()

    async def test_media_types_for_all_supported_formats(self, root: Path) -> None:
        (root / "a.md").write_text("# hi")
        (root / "b.pdf").write_bytes(make_pdf([["x"]]))
        (root / "c.docx").write_bytes(make_docx())
        found = {
            n: (await loader(root, max_bytes=10**6).load(n)).source.media_type
            for n in ["a.md", "b.pdf", "c.docx"]
        }
        assert found == {
            "a.md": "text/markdown",
            "b.pdf": "application/pdf",
            "c.docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }

    async def test_absolute_path_inside_root_and_dotdot_that_stays_inside(self, root: Path) -> None:
        (root / "sub").mkdir()
        (root / "sub" / "a.txt").write_text("x")
        (root / "b.txt").write_text("y")
        ld = loader(root)
        assert (await ld.load(str(root / "sub" / "a.txt"))).data == b"x"
        assert (await ld.load("sub/../b.txt")).source.uri == "file:///b.txt"

    async def test_unicode_file_names(self, root: Path) -> None:
        (root / "résumé 文書.txt").write_text("contenu")
        raw = await loader(root).load("résumé 文書.txt")
        assert raw.source.uri == "file:///r%C3%A9sum%C3%A9%20%E6%96%87%E6%9B%B8.txt"

    async def test_size_limit_boundary_counts_bytes(self, root: Path) -> None:
        (root / "exact.txt").write_bytes(b"x" * 100)
        (root / "over.txt").write_bytes(b"x" * 101)
        ld = loader(root, max_bytes=100)
        assert len((await ld.load("exact.txt")).data) == 100
        with pytest.raises(PipelineException) as info:
            await ld.load("over.txt")
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED
        assert info.value.error.source_uri == "file:///over.txt"

    async def test_file_that_grows_after_stat_is_still_bounded(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (root / "grow.txt").write_bytes(b"x" * 50)
        real_fstat = os.fstat

        def lying_fstat(fd: int) -> os.stat_result:
            fake = list(real_fstat(fd))
            fake[stat.ST_SIZE] = 10  # claims 10 bytes; 50 are really there
            return os.stat_result(fake)

        monkeypatch.setattr(os, "fstat", lying_fstat)
        with pytest.raises(PipelineException) as info:
            await loader(root, max_bytes=20).load("grow.txt")
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    async def test_empty_file(self, root: Path) -> None:
        (root / "empty.txt").write_bytes(b"")
        with pytest.raises(PipelineException) as info:
            await loader(root).load("empty.txt")
        assert code_of(info) is ErrorCode.EMPTY

    @pytest.mark.parametrize(
        ("name", "data", "code"),
        [
            ("a.exe", b"MZ\x00", ErrorCode.UNSUPPORTED),
            ("a.csv", b"a,b", ErrorCode.UNSUPPORTED),
            ("disguised.txt", b"%PDF-1.4 ...", ErrorCode.INVALID_INPUT),
            ("fake.pdf", b"hello", ErrorCode.INVALID_INPUT),
            ("fake.docx", b"hello", ErrorCode.INVALID_INPUT),
            ("bin.md", b"abc\x00def", ErrorCode.INVALID_INPUT),
        ],
    )
    async def test_unsupported_and_mismatched_files(
        self, root: Path, name: str, data: bytes, code: ErrorCode
    ) -> None:
        (root / name).write_bytes(data)
        with pytest.raises(PipelineException) as info:
            await loader(root).load(name)
        assert code_of(info) is code

    async def test_missing_file_and_directory_target(self, root: Path) -> None:
        (root / "dir").mkdir()
        ld = loader(root)
        with pytest.raises(PipelineException) as info:
            await ld.load("nope.txt")
        assert code_of(info) is ErrorCode.NOT_FOUND
        with pytest.raises(PipelineException) as info:
            await ld.load("missing/dir/file.txt")
        assert code_of(info) is ErrorCode.NOT_FOUND
        with pytest.raises(PipelineException) as info:
            await ld.load(".")
        assert code_of(info) is ErrorCode.INVALID_INPUT
        with pytest.raises(PipelineException) as info:
            await ld.load("dir.txt/x")
        assert code_of(info) is ErrorCode.NOT_FOUND

    async def test_directory_named_like_a_file_is_not_read(self, root: Path) -> None:
        (root / "tricky.txt").mkdir()
        with pytest.raises(PipelineException) as info:
            await loader(root).load("tricky.txt")
        assert code_of(info) is ErrorCode.ACCESS_DENIED

    @pytest.mark.parametrize("location", ["", "a\x00.txt", "x" * 1025])
    async def test_invalid_locations(self, root: Path, location: str) -> None:
        with pytest.raises(PipelineException) as info:
            await loader(root).load(location)
        assert code_of(info) is ErrorCode.INVALID_INPUT

    async def test_unrepresentable_uri_is_rejected(self, root: Path) -> None:
        folder = Path(*["é" * 100] * 4)  # percent-encoded form exceeds the 2048-char URI bound
        (root / folder).mkdir(parents=True)
        (root / folder / "a.txt").write_text("x")
        with pytest.raises(PipelineException) as info:
            await loader(root).load(str(folder / "a.txt"))
        assert code_of(info) is ErrorCode.INVALID_INPUT

    async def test_conforms_to_loader_protocol(self, root: Path) -> None:
        assert isinstance(loader(root), DocumentLoader)

    def test_constructor_validation_and_repr(self, root: Path, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="positive"):
            LocalFileLoader(root, max_bytes=0)
        with pytest.raises(ValueError, match="existing directory"):
            LocalFileLoader(tmp_path / "missing", max_bytes=10)
        (tmp_path / "file.txt").write_text("x")
        with pytest.raises(ValueError, match="existing directory"):
            LocalFileLoader(tmp_path / "file.txt", max_bytes=10)
        assert str(root) not in repr(loader(root))


class TestConfinement:
    @pytest.mark.parametrize(
        "location",
        ["../outside.txt", "sub/../../outside.txt", "../corpus_evil/x.txt", "/etc/hosts"],
    )
    async def test_traversal_and_outside_absolute_paths_are_denied(
        self, root: Path, location: str
    ) -> None:
        (root.parent / "outside.txt").write_text("secret")
        with pytest.raises(PipelineException) as info:
            await loader(root).load(location)
        assert code_of(info) is ErrorCode.ACCESS_DENIED
        assert "outside" in info.value.error.message

    async def test_sibling_directory_with_common_prefix_is_outside(self, root: Path) -> None:
        sibling = root.parent / "corpus-evil"
        sibling.mkdir()
        (sibling / "x.txt").write_text("nope")
        with pytest.raises(PipelineException) as info:
            await loader(root).load(str(sibling / "x.txt"))
        assert code_of(info) is ErrorCode.ACCESS_DENIED

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    async def test_symlinked_file_is_refused_even_when_target_is_inside_root(
        self, root: Path
    ) -> None:
        (root / "real.txt").write_text("data")
        (root / "link.txt").symlink_to(root / "real.txt")
        with pytest.raises(PipelineException) as info:
            await loader(root).load("link.txt")
        assert code_of(info) is ErrorCode.ACCESS_DENIED
        assert "symbolic" in info.value.error.message

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    async def test_symlink_to_outside_file_and_directory_is_refused(
        self, root: Path, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        (root / "escape.txt").symlink_to(outside / "secret.txt")
        (root / "escape_dir").symlink_to(outside, target_is_directory=True)
        ld = loader(root)
        for location in ("escape.txt", "escape_dir/secret.txt"):
            with pytest.raises(PipelineException) as info:
                await ld.load(location)
            assert code_of(info) is ErrorCode.ACCESS_DENIED

    @pytest.mark.skipif(sys.platform == "win32", reason="no FIFOs on Windows")
    async def test_special_files_are_not_read(self, root: Path) -> None:
        os.mkfifo(root / "pipe.txt")
        with pytest.raises(PipelineException) as info:
            await loader(root).load("pipe.txt")
        assert code_of(info) is ErrorCode.ACCESS_DENIED

    @pytest.mark.parametrize(
        "name",
        [
            ".env", ".env.local", ".hidden.txt", "id_rsa", "server.pem", "api.key",
            "my_secrets.txt", "passwords.md", "credentials.txt", "aws_credentials.md",
            "private_key.txt", "cert.p12", "wallet.kdbx",
        ],
    )  # fmt: skip
    async def test_hidden_and_sensitive_files_are_denied(self, root: Path, name: str) -> None:
        (root / name).write_text("TOKEN=abc")
        with pytest.raises(PipelineException) as info:
            await loader(root).load(name)
        assert code_of(info) is ErrorCode.ACCESS_DENIED

    async def test_hidden_directory_component_is_denied(self, root: Path) -> None:
        (root / ".git").mkdir()
        (root / ".git" / "notes.txt").write_text("x")
        with pytest.raises(PipelineException) as info:
            await loader(root).load(".git/notes.txt")
        assert code_of(info) is ErrorCode.ACCESS_DENIED

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX perms")
    async def test_unreadable_file(self, root: Path) -> None:
        path = root / "locked.txt"
        path.write_text("x")
        path.chmod(0)
        try:
            with pytest.raises(PipelineException) as info:
                await loader(root).load("locked.txt")
            assert code_of(info) is ErrorCode.ACCESS_DENIED
        finally:
            path.chmod(0o600)

    def test_sensitive_reason_classification(self) -> None:
        assert sensitive_reason(".bashrc") == "hidden"
        assert sensitive_reason("Secrets.txt") == "sensitive"
        assert sensitive_reason("notes.txt") is None
        assert sensitive_reason("tokenization.md") is None


class TestDiscovery:
    def build(self, root: Path) -> None:
        (root / "b.txt").write_text("b")
        (root / "a.md").write_text("# a")
        (root / "C.pdf").write_bytes(make_pdf([["c"]]))
        (root / "z_notes.csv").write_text("x")
        (root / ".env").write_text("K=V")
        (root / "api_key.txt").write_text("k")
        (root / "sub").mkdir()
        (root / "sub" / "deep.txt").write_text("d")
        (root / "sub" / "inner").mkdir()
        (root / "sub" / "inner" / "deeper.txt").write_text("dd")
        (root / ".hidden").mkdir()
        (root / ".hidden" / "h.txt").write_text("h")

    async def test_non_recursive_is_sorted_and_reports_skips(self, root: Path) -> None:
        self.build(root)
        result = await loader(root).discover()
        assert result.locations == ("C.pdf", "a.md", "b.txt")
        reasons = {s.path: s.reason for s in result.skipped}
        assert reasons[".env"] == "hidden"
        assert reasons["api_key.txt"] == "sensitive"
        assert reasons["z_notes.csv"] == "unsupported_extension"
        assert reasons["sub"] == "subdirectory (not recursive)"
        assert result.skipped_total == len(result.skipped) == 5

    async def test_recursive_discovery_is_deterministic(self, root: Path) -> None:
        self.build(root)
        first = await loader(root).discover(recursive=True)
        second = await loader(root).discover(recursive=True)
        assert first == second
        assert first.locations == (
            "C.pdf",
            "a.md",
            "b.txt",
            "sub/deep.txt",
            "sub/inner/deeper.txt",
        )

    async def test_depth_limit_is_explicit(self, root: Path) -> None:
        self.build(root)
        result = await loader(root, max_depth=0).discover(recursive=True)
        assert "sub/deep.txt" not in result.locations
        assert {s.path: s.reason for s in result.skipped}["sub"] == "max_depth"
        one = await loader(root, max_depth=1).discover(recursive=True)
        assert "sub/deep.txt" in one.locations
        assert "sub/inner/deeper.txt" not in one.locations

    async def test_discover_a_subdirectory_and_a_single_file(self, root: Path) -> None:
        self.build(root)
        sub = await loader(root).discover("sub", recursive=True)
        assert sub.locations == ("sub/deep.txt", "sub/inner/deeper.txt")
        single = await loader(root).discover("b.txt")
        assert single.locations == ("b.txt",)

    async def test_discover_single_unsupported_file_and_denied_paths(self, root: Path) -> None:
        self.build(root)
        ld = loader(root)
        with pytest.raises(PipelineException) as info:
            await ld.discover("z_notes.csv")
        assert code_of(info) is ErrorCode.UNSUPPORTED
        with pytest.raises(PipelineException) as info:
            await ld.discover("..")
        assert code_of(info) is ErrorCode.ACCESS_DENIED
        with pytest.raises(PipelineException) as info:
            await ld.discover(".hidden")
        assert code_of(info) is ErrorCode.ACCESS_DENIED
        with pytest.raises(PipelineException) as info:
            await ld.discover("missing")
        assert code_of(info) is ErrorCode.NOT_FOUND

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    async def test_symlinks_are_skipped_and_never_followed(
        self, root: Path, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        (root / "real.txt").write_text("real")
        (root / "link.txt").symlink_to(root / "real.txt")
        (root / "linked_dir").symlink_to(outside, target_is_directory=True)
        (root / "loop").symlink_to(root, target_is_directory=True)
        result = await loader(root).discover(recursive=True)
        assert result.locations == ("real.txt",)
        assert {s.path: s.reason for s in result.skipped} == {
            "link.txt": "symlink",
            "linked_dir": "symlink",
            "loop": "symlink",
        }

    async def test_too_many_files_is_an_error_not_a_truncation(self, root: Path) -> None:
        for i in range(5):
            (root / f"f{i}.txt").write_text("x")
        assert len((await loader(root, max_files=5).discover()).locations) == 5
        with pytest.raises(PipelineException) as info:
            await loader(root, max_files=4).discover()
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    @pytest.mark.skipif(sys.platform == "win32", reason="no FIFOs on Windows")
    async def test_special_files_are_skipped(self, root: Path) -> None:
        os.mkfifo(root / "pipe.txt")
        result = await loader(root).discover()
        assert result.locations == ()
        assert result.skipped[0].reason == "not_regular_file"

    async def test_skip_report_is_bounded(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(local, "_MAX_SKIPPED_REPORTED", 3)
        for i in range(6):
            (root / f"f{i}.csv").write_text("x")
        result = await loader(root).discover()
        assert (len(result.skipped), result.skipped_total) == (3, 6)

    async def test_scan_bound(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(local, "_MAX_SCANNED_ENTRIES", 3)
        for i in range(6):
            (root / f"f{i}.csv").write_text("x")
        with pytest.raises(PipelineException) as info:
            await loader(root).discover()
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX perms")
    async def test_unreadable_directory(self, root: Path) -> None:
        locked = root / "locked"
        locked.mkdir()
        locked.chmod(0)
        try:
            with pytest.raises(PipelineException) as info:
                await loader(root).discover(recursive=True)
            assert code_of(info) is ErrorCode.ACCESS_DENIED
        finally:
            locked.chmod(0o700)
