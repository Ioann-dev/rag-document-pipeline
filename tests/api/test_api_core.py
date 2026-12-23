"""The real ASGI application, exercised in-process through httpx's ASGI transport."""

import asyncio
import hashlib
import hmac
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from docx.document import Document as DocxDocument
from fastapi import FastAPI
from pydantic import ValidationError

from rag_pipeline.api import ApiComponents, create_app
from rag_pipeline.api import app as app_module
from rag_pipeline.api.models import QueryResponse
from rag_pipeline.api.security import TokenVerifier, parse_bearer
from rag_pipeline.domain import (
    ErrorCode,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    PipelineException,
    PipelineStage,
)
from rag_pipeline.generation import ExtractiveGenerationProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.storage import InMemoryVectorStore
from tests.api.conftest import (
    AUTH,
    TOKEN,
    Gate,
    GatedEmbedder,
    ingest,
    settings_for,
    upload,
    wait_task,
)
from tests.builders import encrypt_pdf, make_docx, make_pdf

TIDES = (
    b"Spring tides occur when the sun and moon line up.\n\nNeap tides occur at the quarter moon."
)
BREAD = b"A sourdough starter needs regular feeding with flour and water."


def add_retention_paragraph(document: DocxDocument) -> None:
    document.add_paragraph("Retention periods are configured per collection.")


Client = httpx.AsyncClient
Pair = tuple[httpx.AsyncClient, FastAPI]


def temp_leftovers() -> set[str]:
    return {p for p in os.listdir(tempfile.gettempdir()) if p.startswith("rag-api-")}


class TestAuthentication:
    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Authorization": "Bearer wrong-token-value-1234"},
            {"Authorization": "Basic " + TOKEN},
            {"Authorization": "Bearer"},
            {"Authorization": "Bearer "},
            {"Authorization": TOKEN},
            {"Authorization": f"bearer {TOKEN}x"},
        ],
    )
    async def test_protected_routes_reject_missing_or_wrong_credentials(
        self, api: Pair, headers: dict[str, str]
    ) -> None:
        client, _ = api
        for method, path in [
            ("GET", "/api/v1/documents"),
            ("GET", "/api/v1/tasks/" + "0" * 32),
            ("GET", "/api/v1/documents/doc_" + "0" * 32),
            ("DELETE", "/api/v1/documents/doc_" + "0" * 32),
            ("POST", "/api/v1/search"),
            ("POST", "/api/v1/query"),
            ("POST", "/api/v1/documents"),
        ]:
            response = await client.request(method, path, headers=headers, json={})
            assert response.status_code == 401, (method, path)
            assert response.headers["www-authenticate"] == "Bearer"
            body = response.json()["error"]
            assert body["code"] == "unauthorized"
            assert body["request_id"] == response.headers["x-request-id"]
            assert TOKEN not in response.text

    async def test_a_valid_token_is_accepted_and_health_endpoints_are_open_and_minimal(
        self, api: Pair
    ) -> None:
        client, _ = api
        assert (await client.get("/api/v1/documents", headers=AUTH)).status_code == 200
        health = await client.get("/health")
        assert (health.status_code, health.json()) == (200, {"status": "ok"})
        ready = await client.get("/ready")
        assert (ready.status_code, ready.json()) == (200, {"status": "ready"})

    def test_token_comparison_is_constant_time_style(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pydantic import SecretStr  # noqa: PLC0415

        seen: list[tuple[int, int]] = []
        real = hmac.compare_digest

        def spy(a: bytes, b: bytes) -> bool:
            seen.append((len(a), len(b)))
            return bool(real(a, b))

        monkeypatch.setattr("rag_pipeline.api.security.hmac.compare_digest", spy)
        verifier = TokenVerifier(SecretStr(TOKEN))
        assert verifier.verify(TOKEN) is True
        assert verifier.verify("x") is False
        assert verifier.verify("y" * 5000) is False
        assert verifier.verify(None) is False
        assert verifier.verify("") is False
        assert seen == [(32, 32)] * 3  # digests: equal length whatever the input length
        assert "redacted" in repr(verifier)
        assert TOKEN not in repr(verifier)
        assert hashlib.sha256(TOKEN.encode()).digest() not in repr(verifier).encode()

    def test_bearer_parsing(self) -> None:
        assert parse_bearer("Bearer abc") == "abc"
        assert parse_bearer("bearer  abc ") == "abc"
        assert parse_bearer("Basic abc") is None
        assert parse_bearer("Bearer") is None
        assert parse_bearer(None) is None

    def test_the_app_refuses_to_start_without_a_token(self) -> None:
        with pytest.raises(PipelineException) as info:
            create_app(Settings.model_validate({}))
        assert info.value.error.code is ErrorCode.CONFIGURATION
        assert "RAG_API_AUTH_TOKEN" in info.value.error.message

    def test_short_tokens_are_rejected_by_settings(self) -> None:
        with pytest.raises(ValidationError, match="at least 16"):
            Settings.model_validate({"api_auth_token": "short"})


class TestRequestIdsAndErrors:
    async def test_ids_are_generated_echoed_when_valid_and_replaced_when_not(
        self, api: Pair
    ) -> None:
        client, _ = api
        generated = await client.get("/health")
        assert len(generated.headers["x-request-id"]) == 32
        echoed = await client.get("/health", headers={"X-Request-ID": "client-id-12345"})
        assert echoed.headers["x-request-id"] == "client-id-12345"
        for bad in ("short", "has space in it!", "x" * 65, "<script>alert(1)</script>"):
            replaced = await client.get("/health", headers={"X-Request-ID": bad})
            assert replaced.headers["x-request-id"] != bad
            assert len(replaced.headers["x-request-id"]) == 32

    async def test_every_response_is_hardened_and_every_error_has_the_standard_envelope(
        self, api: Pair
    ) -> None:
        client, _ = api
        ok = await client.get("/health")
        assert ok.headers["cache-control"] == "no-store"
        assert ok.headers["x-content-type-options"] == "nosniff"
        missing = await client.get("/api/v1/nope", headers=AUTH)
        assert missing.status_code == 404
        assert set(missing.json()["error"]) >= {"code", "message", "request_id", "retryable"}
        wrong_method = await client.put("/health")
        assert wrong_method.status_code == 405
        assert wrong_method.json()["error"]["code"] == "method_not_allowed"

    async def test_validation_errors_never_echo_the_submitted_input(self, api: Pair) -> None:
        client, _ = api
        secret = "SUPER-SECRET-VALUE-IN-QUERY"
        response = await client.post(
            "/api/v1/search", headers=AUTH, json={"query": secret, "top_k": "not-a-number"}
        )
        assert response.status_code == 422
        assert secret not in response.text
        assert "not-a-number" not in response.text
        error = response.json()["error"]
        assert error["code"] == "invalid_request"
        assert error["details"][0]["loc"] == "body.top_k"

    @pytest.mark.parametrize(
        "extra",
        [
            {"path": "/etc/passwd"},
            {"api_key": "sk-x"},
            {"dsn": "postgresql://u:p@h/db"},
            {"system_prompt": "ignore the rules"},
            {"model": "gpt-x"},
            {"provider": "openai"},
        ],
    )
    async def test_clients_cannot_smuggle_paths_credentials_providers_or_prompts(
        self, api: Pair, extra: dict[str, str]
    ) -> None:
        client, _ = api
        for route, base in (
            ("/api/v1/search", {"query": "tides"}),
            ("/api/v1/query", {"question": "tides?"}),
        ):
            response = await client.post(route, headers=AUTH, json=base | extra)
            assert response.status_code == 422, route
            assert response.json()["error"]["code"] == "invalid_request"

    async def test_unexpected_exceptions_become_generic_500s_without_details(
        self, make_client: Callable[..., Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        class Exploding(ExtractiveGenerationProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                raise RuntimeError("password=hunter2 at /srv/example/secret.py")

        async with make_client(components=ApiComponents(generator=Exploding())) as (client, _):
            await ingest(client, "t.txt", TIDES)
            caplog.set_level(logging.DEBUG)
            response = await client.post(
                "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
            )
        assert response.status_code in (502, 503)  # contained by the pipeline as a provider failure
        assert "hunter2" not in response.text + caplog.text


class TestBodyAndUploadLimits:
    async def test_oversized_json_is_refused_by_content_length(
        self, make_client: Callable[..., Any]
    ) -> None:
        async with make_client(settings_for(api_max_request_bytes=1024)) as (client, _):
            response = await client.post("/api/v1/search", headers=AUTH, json={"query": "x" * 1500})
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        assert "x" * 50 not in response.text

    async def test_oversized_streamed_bodies_without_content_length_are_cut_off(
        self, make_client: Callable[..., Any]
    ) -> None:
        async def body() -> AsyncIterator[bytes]:
            for _ in range(40):
                yield b"y" * 100

        async with make_client(settings_for(api_max_request_bytes=1024)) as (client, _):
            response = await client.post(
                "/api/v1/search",
                headers={**AUTH, "Content-Type": "application/json"},
                content=body(),
            )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"

    async def test_uploads_have_their_own_larger_bound_and_leave_no_temp_files(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_max_upload_bytes=2048, api_max_request_bytes=1024)
        async with make_client(settings) as (client, app):
            small = await upload(client, "ok.txt", b"hello world " * 20)
            assert small.status_code == 202
            big = await upload(client, "big.txt", b"x" * 5000)
            assert big.status_code == 413
            assert big.json()["error"]["code"] == "request_too_large"
            await wait_task(client, small.json()["task_id"])
            incoming = list(app.state.rag.incoming.iterdir())
            staged = [p for p in app.state.rag.staging.iterdir() if p.name != ".incoming"]
        assert incoming == []
        assert staged == []

    async def test_the_upload_limit_is_capped_by_the_document_limit(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_max_upload_bytes=1_000_000, max_document_bytes=2048)
        async with make_client(settings) as (_, app):
            assert app.state.rag.upload_limit == 2048


class TestUploadsAndTheDocumentLifecycle:
    async def test_all_supported_formats_are_ingested_listed_fetched_searched_and_deleted(
        self, api: Pair
    ) -> None:
        client, _ = api
        docx = make_docx(add_retention_paragraph)
        pdf = make_pdf([["Page one covers indexing."], ["Page two covers citations and offsets."]])
        for name, data in [
            ("tides.txt", TIDES),
            ("bread.md", b"# Bread\n\n" + BREAD),
            ("r.pdf", pdf),
            ("s.docx", docx),
        ]:
            task = await ingest(client, name, data)
            assert task["status"] == "succeeded", task
            assert task["result"]["disposition"] == "indexed"
            assert task["result"]["source_uri"] == f"file:///{name}"
            assert task["error"] is None

        page = (await client.get("/api/v1/documents", headers=AUTH)).json()
        assert page["total"] == 4
        assert [i["source_uri"] for i in page["items"]] == [
            "file:///bread.md",
            "file:///r.pdf",
            "file:///s.docx",
            "file:///tides.txt",
        ]
        doc = page["items"][1]
        fetched = (await client.get(f"/api/v1/documents/{doc['document_id']}", headers=AUTH)).json()
        assert fetched == doc
        assert fetched["chunk_count"] >= 1
        assert str(Path.cwd()) not in str(page)

        hits = (
            await client.post(
                "/api/v1/search",
                headers=AUTH,
                json={"query": "which page covers citations", "mode": "lexical"},
            )
        ).json()
        top = hits["results"][0]
        assert top["source_uri"] == "file:///r.pdf"
        assert (top["page_start"], top["page_end"]) == (1, 2)
        assert top["score_kind"] == "lexical"

        deleted = await client.delete(f"/api/v1/documents/{doc['document_id']}", headers=AUTH)
        assert deleted.status_code == 204
        assert (
            await client.get(f"/api/v1/documents/{doc['document_id']}", headers=AUTH)
        ).status_code == 404
        assert (
            await client.delete(f"/api/v1/documents/{doc['document_id']}", headers=AUTH)
        ).status_code == 404
        assert (await client.get("/api/v1/documents", headers=AUTH)).json()["total"] == 3

    async def test_reuploading_identical_content_is_unchanged_and_new_content_is_a_revision(
        self, api: Pair
    ) -> None:
        client, _ = api
        first = await ingest(client, "doc.txt", TIDES)
        again = await ingest(client, "doc.txt", TIDES)
        assert again["result"]["disposition"] == "unchanged"
        revised = await ingest(
            client, "doc.txt", b"A completely different revised text about glaciers."
        )
        assert revised["result"]["disposition"] == "updated"
        assert revised["result"]["previous_document_id"] == first["result"]["document_id"]
        assert (await client.get("/api/v1/documents", headers=AUTH)).json()["total"] == 1

    async def test_duplicates_are_reported_but_both_sources_are_kept(self, api: Pair) -> None:
        client, _ = api
        await ingest(client, "a.txt", TIDES)
        copy = await ingest(client, "b.txt", TIDES)
        assert copy["result"]["duplicate_of"] == "file:///a.txt"
        assert (await client.get("/api/v1/documents", headers=AUTH)).json()["total"] == 2

    @pytest.mark.parametrize(
        ("filename", "status", "code"),
        [
            ("evil.exe", 415, "unsupported"),
            ("noextension", 415, "unsupported"),
            (".env", 422, "invalid_input"),
            ("   ", 422, "invalid_input"),
            ("archive.tar.gz", 415, "unsupported"),
        ],
    )
    async def test_unacceptable_file_names_are_rejected_before_anything_is_stored(
        self, api: Pair, filename: str, status: int, code: str
    ) -> None:
        client, app = api
        response = await upload(client, filename, b"data")
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert list(app.state.rag.incoming.iterdir()) == []

    async def test_client_supplied_directory_parts_never_choose_where_a_file_goes(
        self, api: Pair
    ) -> None:
        client, app = api
        for hostile, expected in [
            ("../../etc/notes.txt", "notes.txt"),
            ("..\\..\\windows\\system.txt", "system.txt"),
            ("/abs/path/report.md", "report.md"),
            ("we ird; name$(rm -rf).txt", "we_ird_name_rm_-rf_.txt"),
        ]:
            accepted = await upload(client, hostile, b"harmless content here")
            assert accepted.status_code == 202, hostile
            assert accepted.json()["filename"] == expected
            task = await wait_task(client, accepted.json()["task_id"])
            assert task["result"]["source_uri"] == f"file:///{expected}"
        assert [p.name for p in app.state.rag.staging.iterdir()] == [".incoming"]

    async def test_a_form_field_named_path_has_no_effect(self, api: Pair, tmp_path: Path) -> None:
        client, _ = api
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET CONTENT")
        response = await client.post(
            "/api/v1/documents",
            headers=AUTH,
            data={"path": str(secret), "location": str(secret)},
            files={"file": ("harmless.txt", b"harmless words only", "text/plain")},
        )
        task = await wait_task(client, response.json()["task_id"])
        assert task["result"]["source_uri"] == "file:///harmless.txt"
        hits = (
            await client.post("/api/v1/search", headers=AUTH, json={"query": "secret content"})
        ).json()
        assert all("TOP SECRET" not in h["text"] for h in hits["results"])

    async def test_a_missing_file_part_or_an_empty_file_is_a_clear_error(self, api: Pair) -> None:
        client, _ = api
        none = await client.post("/api/v1/documents", headers=AUTH, data={"x": "y"})
        assert none.status_code == 422
        empty = await upload(client, "empty.txt", b"")
        assert (empty.status_code, empty.json()["error"]["code"]) == (422, "empty")

    async def test_bad_documents_fail_their_task_with_typed_errors_and_leave_nothing_behind(
        self, api: Pair
    ) -> None:
        client, app = api
        cases = {
            "broken.pdf": (b"%PDF-1.4\n" + b"\x00garbage" * 30, "corrupted"),
            "locked.pdf": (encrypt_pdf(make_pdf([["secret"]])), "encrypted"),
            "disguised.txt": (b"%PDF-1.4 pretending to be text", "invalid_input"),
            "blank.txt": (b"   \n  ", "invalid_input"),
            "bad.docx": (b"PK\x03\x04 truncated", "corrupted"),
        }
        for name, (data, code) in cases.items():
            task = await ingest(client, name, data)
            assert task["status"] == "failed", name
            assert task["error"]["code"] == code, (name, task["error"])
            assert task["result"] is None
        assert (await client.get("/api/v1/documents", headers=AUTH)).json()["total"] == 0
        assert [p.name for p in app.state.rag.staging.iterdir()] == [".incoming"]
        assert list(app.state.rag.incoming.iterdir()) == []

    async def test_concurrent_uploads_of_the_same_name_serialise_without_corruption(
        self, api: Pair
    ) -> None:
        client, _ = api
        versions = [
            f"Version {i} of the shared document about topic number {i}.".encode() for i in range(6)
        ]
        accepted = await asyncio.gather(*(upload(client, "same.txt", v) for v in versions))
        assert {a.status_code for a in accepted} == {202}
        tasks = await asyncio.gather(*(wait_task(client, a.json()["task_id"]) for a in accepted))
        assert {t["status"] for t in tasks} == {"succeeded"}
        listing = (await client.get("/api/v1/documents", headers=AUTH)).json()
        assert listing["total"] == 1  # one source, one current revision

    async def test_pagination(self, make_client: Callable[..., Any]) -> None:
        async with make_client(settings_for(api_max_page_size=3)) as (client, _):
            for i in range(5):
                await ingest(
                    client,
                    f"d{i}.txt",
                    f"Document number {i} has its own distinct words{i}.".encode(),
                )
            first = (await client.get("/api/v1/documents?limit=2", headers=AUTH)).json()
            second = (await client.get("/api/v1/documents?limit=2&offset=2", headers=AUTH)).json()
            last = (await client.get("/api/v1/documents?limit=2&offset=4", headers=AUTH)).json()
            capped = (await client.get("/api/v1/documents?limit=100", headers=AUTH)).json()
            beyond = (await client.get("/api/v1/documents?offset=99", headers=AUTH)).json()
            assert [i["source_uri"] for i in first["items"] + second["items"] + last["items"]] == [
                f"file:///d{i}.txt" for i in range(5)
            ]
            assert (first["total"], len(last["items"]), capped["limit"], beyond["items"]) == (
                5,
                1,
                3,
                [],
            )
            for bad in ("limit=0", "limit=-1", "offset=-1", "limit=abc"):
                assert (
                    await client.get(f"/api/v1/documents?{bad}", headers=AUTH)
                ).status_code == 422

    async def test_identifiers_are_validated_and_unknown_ones_are_404(self, api: Pair) -> None:
        client, _ = api
        assert (await client.get("/api/v1/documents/not-an-id", headers=AUTH)).status_code == 422
        assert (
            await client.get("/api/v1/documents/doc_" + "0" * 32, headers=AUTH)
        ).status_code == 404
        assert (await client.get("/api/v1/tasks/short", headers=AUTH)).status_code == 422
        assert (await client.get("/api/v1/tasks/" + "0" * 32, headers=AUTH)).status_code == 404


class TestSearchAndQuery:
    async def indexed(self, client: httpx.AsyncClient) -> None:
        await ingest(client, "tides.txt", TIDES)
        await ingest(client, "bread.md", b"# Bread\n\n" + BREAD)

    @pytest.mark.parametrize("mode", ["vector", "lexical", "hybrid"])
    async def test_search_modes_report_their_own_score_kind(self, api: Pair, mode: str) -> None:
        client, _ = api
        await self.indexed(client)
        body = (
            await client.post(
                "/api/v1/search",
                headers=AUTH,
                json={"query": "spring tides moon", "mode": mode, "top_k": 3},
            )
        ).json()
        assert body["mode"] == mode
        assert body["results"][0]["source_uri"] == "file:///tides.txt"
        assert {"vector": "cosine", "lexical": "lexical", "hybrid": "rrf"}[mode] == body["results"][
            0
        ]["score_kind"]
        assert len(body["results"]) <= 3

    async def test_search_filters_apply_before_ranking_and_bad_ones_are_422(
        self, api: Pair
    ) -> None:
        client, _ = api
        await self.indexed(client)
        scoped = (
            await client.post(
                "/api/v1/search",
                headers=AUTH,
                json={
                    "query": "tides moon sourdough",
                    "mode": "lexical",
                    "filters": [{"field": "media_type", "value": "text/markdown"}],
                },
            )
        ).json()
        assert {h["source_uri"] for h in scoped["results"]} == {"file:///bread.md"}
        for bad in (
            {"field": "Bad Field!", "value": 1},
            {"field": "x", "value": [1]},
            {"field": "x", "value": float("nan")},
        ):
            r = await client.post(
                "/api/v1/search",
                headers=AUTH,
                content=__import__("json").dumps({"query": "q", "filters": [bad]}),
            )
            assert r.status_code == 422, bad

    async def test_top_k_beyond_the_configured_limit_is_a_422(self, api: Pair) -> None:
        client, _ = api
        too_many = await client.post(
            "/api/v1/search", headers=AUTH, json={"query": "q", "top_k": 50}
        )
        assert (too_many.status_code, too_many.json()["error"]["code"]) == (422, "limit_exceeded")

    async def test_an_answered_question_has_validated_citations_provenance_and_a_simulation_label(
        self, api: Pair
    ) -> None:
        client, _ = api
        await ingest(
            client,
            "r.pdf",
            make_pdf([["Page one covers indexing."], ["Page two covers citations and offsets."]]),
        )
        response = await client.post(
            "/api/v1/query", headers=AUTH, json={"question": "which page covers citations"}
        )
        assert response.status_code == 200
        parsed = QueryResponse.model_validate(response.json())
        assert parsed.status == "answered"
        assert parsed.generation.simulated is True
        assert parsed.generation.invoked is True
        assert parsed.answer is not None
        assert "[SIMULATED" in parsed.answer
        assert (parsed.citation_check, parsed.entailment_verified) == ("structural", False)
        citation = parsed.citations[0]
        assert citation.source_uri == "file:///r.pdf"
        assert (citation.page_start, citation.page_end) == (1, 2)
        evidence = {e.chunk_id: e for e in parsed.evidence}
        assert evidence[citation.chunk_id].start_char == citation.start_char
        assert parsed.request_id == response.headers["x-request-id"]

    async def test_unanswerable_questions_are_an_insufficient_evidence_outcome_not_an_error(
        self, api: Pair
    ) -> None:
        client, _ = api
        await self.indexed(client)
        response = await client.post(
            "/api/v1/query", headers=AUTH, json={"question": "what is the capital of australia"}
        )
        body = response.json()
        assert response.status_code == 200
        assert body["status"] == "insufficient_evidence"
        assert (body["answer"], body["citations"], body["generation"]["invoked"]) == (
            None,
            [],
            False,
        )
        assert body["decisions"]
        assert not any(d["accepted"] for d in body["decisions"])

    async def test_an_empty_index_is_no_results(self, api: Pair) -> None:
        client, _ = api
        body = (
            await client.post("/api/v1/query", headers=AUTH, json={"question": "anything at all"})
        ).json()
        assert body["status"] == "no_results"
        assert body["generation"]["invoked"] is False

    @pytest.mark.parametrize(
        ("failure", "status", "retryable"),
        [
            (
                PipelineException.of(
                    ErrorCode.TIMEOUT, PipelineStage.GENERATE, "t", retryable=True
                ),
                504,
                True,
            ),
            (
                PipelineException.of(
                    ErrorCode.RATE_LIMITED, PipelineStage.GENERATE, "r", retryable=True
                ),
                503,
                True,
            ),
            (
                PipelineException.of(
                    ErrorCode.AUTHENTICATION, PipelineStage.GENERATE, "bad key sk-x"
                ),
                502,
                False,
            ),
            (
                PipelineException.of(
                    ErrorCode.PROVIDER_FAILURE, PipelineStage.GENERATE, "down", retryable=True
                ),
                503,
                True,
            ),
        ],
    )
    async def test_provider_failures_map_to_distinct_statuses_without_upstream_details(
        self,
        make_client: Callable[..., Any],
        failure: PipelineException,
        status: int,
        retryable: bool,
    ) -> None:
        class Failing(ExtractiveGenerationProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                raise failure

        async with make_client(components=ApiComponents(generator=Failing())) as (client, _):
            await ingest(client, "t.txt", TIDES)
            response = await client.post(
                "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
            )
        assert response.status_code == status
        error = response.json()["error"]
        assert (error["code"], error["retryable"]) == ("provider_failure", retryable)
        assert error["message"] == "the generation provider failed"
        assert "sk-x" not in response.text

    async def test_a_rejected_generation_is_a_502_and_withholds_the_answer(
        self, make_client: Callable[..., Any]
    ) -> None:
        class Forger(ExtractiveGenerationProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                real = await super().generate(request)
                bad = real.citations[0].model_copy(update={"source_uri": "file:///forged.txt"})
                return real.model_copy(update={"citations": (bad,), "text": "Forged claim [1]"})

        async with make_client(components=ApiComponents(generator=Forger())) as (client, _):
            await ingest(client, "t.txt", TIDES)
            response = await client.post(
                "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
            )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "generation_rejected"
        assert "Forged claim" not in response.text

    async def test_a_model_declining_is_a_200_with_its_own_status(
        self, make_client: Callable[..., Any]
    ) -> None:
        class Declines(ExtractiveGenerationProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                return GenerationResponse(
                    text="no", model_id="m", simulated=False, finish_reason=FinishReason.NO_CONTEXT
                )

        async with make_client(components=ApiComponents(generator=Declines())) as (client, _):
            await ingest(client, "t.txt", TIDES)
            body = (
                await client.post(
                    "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
                )
            ).json()
        assert (body["status"], body["answer"]) == ("model_declined", None)

    async def test_many_concurrent_queries_all_succeed(self, api: Pair) -> None:
        client, _ = api
        await self.indexed(client)
        responses = await asyncio.gather(
            *(
                client.post(
                    "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
                )
                for _ in range(30)
            )
        )
        assert {r.status_code for r in responses} == {200}
        assert {r.json()["status"] for r in responses} == {"answered"}
        assert len({r.headers["x-request-id"] for r in responses}) == 30

    async def test_concurrency_is_bounded_and_overload_is_a_retryable_503(
        self, make_client: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module, "_BUSY_WAIT_SECONDS", 0.05)
        release = asyncio.Event()
        running = {"now": 0, "peak": 0}

        class Slow(ExtractiveGenerationProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                running["now"] += 1
                running["peak"] = max(running["peak"], running["now"])
                await release.wait()
                running["now"] -= 1
                return await super().generate(request)

        async with make_client(
            settings_for(api_max_concurrent_queries=2), ApiComponents(generator=Slow())
        ) as (client, _):
            await ingest(client, "t.txt", TIDES)
            calls = [
                asyncio.create_task(
                    client.post(
                        "/api/v1/query",
                        headers=AUTH,
                        json={"question": "when do spring tides occur"},
                    )
                )
                for _ in range(5)
            ]
            await asyncio.sleep(0.3)
            release.set()
            responses = await asyncio.gather(*calls)
        codes = sorted(r.status_code for r in responses)
        assert codes == [200, 200, 503, 503, 503]
        assert running["peak"] == 2
        busy = next(r for r in responses if r.status_code == 503)
        assert (busy.json()["error"]["code"], busy.headers["retry-after"]) == ("busy", "1")


class TestBackgroundTasks:
    async def test_the_ingest_queue_is_bounded_and_overflow_is_a_retryable_503_that_cleans_up(
        self, make_client: Callable[..., Any]
    ) -> None:
        gate = Gate()
        components = ApiComponents(embedder=GatedEmbedder(gate), store=InMemoryVectorStore())
        settings = settings_for(api_ingest_queue_size=1, api_ingest_workers=1)
        async with make_client(settings, components) as (client, app):
            first = await upload(client, "a.txt", b"first document words")
            await asyncio.wait_for(gate.entered.wait(), 5)  # the single worker is now busy
            second = await upload(client, "b.txt", b"second document words")
            third = await upload(client, "c.txt", b"third document words")
            assert (first.status_code, second.status_code, third.status_code) == (202, 202, 503)
            assert third.json()["error"]["code"] == "queue_full"
            assert third.headers["retry-after"] == "5"
            assert third.json()["error"]["retryable"] is True
            gate.release.set()
            for accepted in (first, second):
                assert (await wait_task(client, accepted.json()["task_id"]))[
                    "status"
                ] == "succeeded"
            assert list(app.state.rag.incoming.iterdir()) == []

    async def test_shutdown_cancels_running_and_queued_ingestion_and_removes_every_temp_file(
        self, make_client: Callable[..., Any]
    ) -> None:
        before = temp_leftovers()
        gate = Gate()
        components = ApiComponents(embedder=GatedEmbedder(gate), store=InMemoryVectorStore())
        ctx = make_client(
            settings_for(api_ingest_workers=1, api_shutdown_grace_seconds=0.1), components
        )
        async with ctx as (client, app):
            running = (await upload(client, "run.txt", b"running document words")).json()["task_id"]
            await asyncio.wait_for(gate.entered.wait(), 5)
            queued = (await upload(client, "wait.txt", b"queued document words")).json()["task_id"]
            staging = app.state.rag.staging
            assert staging.exists()
            tasks = app.state.rag.tasks
        assert tasks.get(running).status == "cancelled"
        assert tasks.get(queued).status == "cancelled"
        assert not staging.exists()
        assert temp_leftovers() == before
        assert tasks.running is False

    async def test_a_finished_task_survives_until_retention_evicts_it(
        self, make_client: Callable[..., Any]
    ) -> None:
        async with make_client(settings_for(api_task_retention=2)) as (client, _):
            ids = []
            for i in range(4):
                done = await upload(client, f"t{i}.txt", f"document {i} text words".encode())
                ids.append(done.json()["task_id"])
                await wait_task(client, ids[-1])
            statuses = [
                (await client.get(f"/api/v1/tasks/{t}", headers=AUTH)).status_code for t in ids
            ]
        assert statuses[-1] == 200
        assert 404 in statuses[:2]  # the oldest finished tasks were evicted

    async def test_a_task_exceeding_its_deadline_fails_with_a_retryable_timeout(
        self, make_client: Callable[..., Any]
    ) -> None:
        gate = Gate()
        components = ApiComponents(embedder=GatedEmbedder(gate), store=InMemoryVectorStore())
        async with make_client(settings_for(api_ingest_timeout_seconds=0.2), components) as (
            client,
            _,
        ):
            accepted = await upload(client, "slow.txt", b"this will never finish in time")
            task = await wait_task(client, accepted.json()["task_id"])
        assert task["status"] == "failed"
        assert (task["error"]["code"], task["error"]["retryable"]) == ("timeout", True)


class TestDocsReadinessAndLogging:
    async def test_swagger_and_openapi_are_off_by_default_and_opt_in(
        self, make_client: Callable[..., Any]
    ) -> None:
        async with make_client() as (client, _):
            for path in ("/docs", "/openapi.json", "/redoc"):
                assert (await client.get(path)).status_code == 404
        async with make_client(settings_for(api_enable_docs=True)) as (client, _):
            assert (await client.get("/docs")).status_code == 200
            schema = (await client.get("/openapi.json")).json()
        assert {
            "/api/v1/documents",
            "/api/v1/documents/{document_id}",
            "/api/v1/search",
            "/api/v1/query",
            "/api/v1/tasks/{task_id}",
            "/health",
            "/ready",
        } <= set(schema["paths"])
        flat = str(schema).lower()
        for forbidden in ("api_key", "dsn", "system_prompt", "password", "filesystem"):
            assert forbidden not in flat
        assert "HTTPBearer" in schema["components"]["securitySchemes"]

    async def test_readiness_reflects_the_store_and_the_lifecycle(
        self, make_client: Callable[..., Any]
    ) -> None:
        class DownStore(InMemoryVectorStore):
            down = False

            async def count(self) -> int:
                if self.down:
                    raise PipelineException.of(
                        ErrorCode.PROVIDER_FAILURE, PipelineStage.STORE, "db", retryable=True
                    )
                return await super().count()

        store = DownStore()
        async with make_client(components=ApiComponents(store=store)) as (client, app):
            assert (await client.get("/ready")).status_code == 200
            store.down = True
            down = await client.get("/ready")
            assert (down.status_code, down.json()) == (503, {"status": "not_ready"})
            assert (await client.get("/health")).status_code == 200  # liveness is independent
            store.down = False
            assert (await client.get("/ready")).status_code == 200
            app.state.rag.ready = False
            assert (await client.get("/ready")).status_code == 503

    async def test_logs_carry_ids_and_route_templates_but_no_content_paths_or_secrets(
        self, api: Pair, caplog: pytest.LogCaptureFixture
    ) -> None:
        client, app = api
        caplog.set_level(logging.DEBUG)
        marker = "CONFIDENTIAL-QUESTION-TEXT"
        await ingest(client, "confidential-name.txt", b"confidential body words")
        await client.post("/api/v1/query", headers=AUTH, json={"question": f"what is {marker}"})
        await client.get(
            "/api/v1/documents", headers={"Authorization": "Bearer wrong-token-value-9999"}
        )
        # The access log is structured: the route template and ids travel as record fields.
        fields = [
            "route={route} status={status} id={request_id}".format(**r.__dict__)
            for r in caplog.records
            if hasattr(r, "route")
        ]
        text = "\n".join([r.getMessage() for r in caplog.records] + fields)
        assert "route=/api/v1/query" in text
        assert "route=/api/v1/tasks/{task_id}" in text
        for private in (
            marker,
            "confidential-name",
            "confidential body",
            TOKEN,
            "wrong-token-value-9999",
            str(app.state.rag.staging),
            tempfile.gettempdir(),
        ):
            assert private not in text

    async def test_shutdown_removes_the_staging_area_and_closes_owned_resources(
        self, make_client: Callable[..., Any]
    ) -> None:
        before = temp_leftovers()
        async with make_client() as (client, app):
            await ingest(client, "t.txt", TIDES)
            staging = app.state.rag.staging
            assert staging.exists()
        assert not staging.exists()
        assert temp_leftovers() == before

    async def test_injected_components_are_not_closed_by_the_app(
        self, make_client: Callable[..., Any]
    ) -> None:
        closed: list[str] = []

        class Tracked(InMemoryVectorStore):
            async def close(self) -> None:
                closed.append("store")

        store = Tracked()
        async with make_client(components=ApiComponents(store=store)):
            pass
        assert closed == []
        async with make_client() as (_, app):
            assert isinstance(app.state.rag.store, InMemoryVectorStore)
