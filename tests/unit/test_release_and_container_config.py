"""Release metadata, explicit-check replacements for ``assert``, and container configuration."""

import re
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import yaml

import rag_pipeline
from rag_pipeline.api.tasks import TaskManager
from rag_pipeline.domain import ErrorCode, PipelineException
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.config import required

ROOT = Path(__file__).resolve().parents[2]


def compose() -> dict[str, Any]:
    loaded = yaml.safe_load((ROOT / "compose.yaml").read_text())
    assert isinstance(loaded, dict)
    return loaded


class TestVersionConsistency:
    def test_one_version_everywhere(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert pyproject["version"] == "1.0.0"
        assert version("rag-document-pipeline") == pyproject["version"]
        assert rag_pipeline.__version__ == pyproject["version"]
        label = f'org.opencontainers.image.version="{pyproject["version"]}"'
        assert label in (ROOT / "Dockerfile").read_text()
        assert f"## [{pyproject['version']}]" in (ROOT / "CHANGELOG.md").read_text()

    def test_maturity_metadata_stays_beta_and_no_license_file_exists(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert "Development Status :: 4 - Beta" in pyproject["classifiers"]
        assert not [p for p in ROOT.iterdir() if p.name.upper().startswith(("LICENSE", "COPYING"))]
        assert "Copyright (c) 2026 Ioann Serediuk" in (ROOT / "README.md").read_text()


class TestExplicitChecksInsteadOfAsserts:
    def test_required_returns_values_and_raises_a_typed_configuration_error(self) -> None:
        assert required("x", "NAME") == "x"
        with pytest.raises(PipelineException, match="RAG_THING is required") as info:
            required(None, "RAG_THING")
        assert info.value.error.code is ErrorCode.CONFIGURATION

    def test_the_package_contains_no_assert_statements(self) -> None:
        offenders = [
            str(p.relative_to(ROOT))
            for p in (ROOT / "src").rglob("*.py")
            if re.search(r"^\s*assert\b", p.read_text(), re.MULTILINE)
        ]
        assert offenders == []  # asserts vanish under `python -O`; use explicit checks

    async def test_a_task_without_a_job_is_skipped_not_crashed(self) -> None:
        manager = TaskManager(queue_size=1, workers=1, job_timeout_seconds=1, retention=1)

        async def never() -> None:  # pragma: no cover - must not run
            raise AssertionError

        task_id = manager.submit(never)  # type: ignore[arg-type]
        record = manager._records[task_id]
        record.job = None
        await manager._run(record)
        assert record.status == "queued"  # untouched: there was nothing to run


class TestDockerfile:
    text = (ROOT / "Dockerfile").read_text()

    def test_every_base_image_is_pinned_by_digest(self) -> None:
        images = re.findall(r"^ARG (?:PYTHON|UV)_IMAGE=(\S+)$", self.text, re.MULTILINE)
        assert len(images) == 2
        assert all(re.search(r"@sha256:[0-9a-f]{64}$", i) for i in images)
        assert not re.search(r":latest\b", self.text)

    def test_runtime_is_unprivileged_and_has_a_healthcheck(self) -> None:
        runtime = self.text.split("AS runtime", 1)[1]
        assert re.search(r"^USER 10001:10001$", runtime, re.MULTILINE)
        assert "HEALTHCHECK" in runtime and "STOPSIGNAL SIGTERM" in runtime
        assert "COPY --from=uv" not in runtime

    def test_no_credentials_are_baked_in_and_locked_installs_are_used(self) -> None:
        assert not re.search(r"^ENV .*(PASSWORD|TOKEN|SECRET|API_KEY)=\S", self.text, re.MULTILINE)
        assert self.text.count("uv sync --locked --no-dev") == 2
        assert "--no-editable" in self.text

    def test_dockerignore_denies_by_default(self) -> None:
        lines = (ROOT / ".dockerignore").read_text().splitlines()
        assert lines[lines.index("*") + 1 :].count("!pyproject.toml") == 1
        allowed = {ln for ln in lines if ln.startswith("!")}
        assert allowed == {"!pyproject.toml", "!uv.lock", "!README.md", "!src/", "!src/**"}


class TestCompose:
    def test_secrets_are_required_from_the_environment_and_never_literal(self) -> None:
        text = (ROOT / "compose.yaml").read_text()
        assert "${RAG_PG_PASSWORD:?" in text and "${RAG_API_AUTH_TOKEN:?" in text
        assert not re.search(r"(PASSWORD|TOKEN): [^$\s\"']", text)

    def test_only_the_api_is_published_and_only_on_loopback(self) -> None:
        services = compose()["services"]
        assert "ports" not in services["postgres"] and "ports" not in services["migrate"]
        assert all(p.startswith("127.0.0.1:") for p in services["app"]["ports"])
        assert compose()["networks"]["backend"]["internal"] is True

    @pytest.mark.parametrize("name", ["app", "migrate", "postgres"])
    def test_every_service_is_hardened_and_limited(self, name: str) -> None:
        svc = compose()["services"][name]
        assert svc["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in svc["security_opt"]
        assert svc["read_only"] is True
        assert svc["mem_limit"] and svc["cpus"] and svc["pids_limit"]
        assert "privileged" not in svc

    def test_migrations_are_an_explicit_gate_and_the_database_is_persistent(self) -> None:
        services = compose()["services"]
        assert (
            services["app"]["depends_on"]["migrate"]["condition"]
            == "service_completed_successfully"
        )
        assert services["migrate"]["depends_on"]["postgres"]["condition"] == "service_healthy"
        assert services["postgres"]["volumes"] == ["pgdata:/var/lib/postgresql/data"]
        assert "pgdata" in compose()["volumes"]
        assert re.search(r"@sha256:[0-9a-f]{64}", services["postgres"]["image"])

    def test_offline_providers_are_the_defaults(self) -> None:
        env = compose()["x-rag-env"]
        assert env["RAG_GENERATION_PROVIDER"].endswith(":-extractive}")
        assert env["RAG_EMBEDDING_PROVIDER"].endswith(":-hashing}")
        assert Settings().generation_provider == "extractive"
