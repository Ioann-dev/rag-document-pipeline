"""Verify the real Docker configuration end to end (stdlib + the docker CLI only).

    python scripts/docker_verify.py                 # full Compose stack (app + PostgreSQL)
    python scripts/docker_verify.py --amd64-smoke   # app only, linux/amd64 (emulated on arm64)

Builds the image, starts an isolated Compose project with throwaway random secrets on a free
loopback port, runs every check, and always removes the project and its volume afterwards. It
touches nothing outside the ``rag-document-pipeline`` Compose project (and, for the amd64 smoke
test, one uniquely named container and volume). Nothing is sent over the network except the
image build's package downloads.
"""

import argparse
import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "examples" / "sample_docs"
PROJECT = "rag-document-pipeline"
IMAGE = "rag-document-pipeline:verify"
FAILURES: list[str] = []


def check(condition: object, message: str) -> None:
    """Record and print one check; the script exits non-zero if any failed."""
    sys.stdout.write(f"{'ok  ' if condition else 'FAIL'} {message}\n")
    if not condition:
        FAILURES.append(message)


def sh(
    *args: str, env: dict[str, str] | None = None, timeout: int = 900
) -> subprocess.CompletedProcess[str]:
    """Run a command, capturing output (never raises on a non-zero exit)."""
    return subprocess.run(
        args, capture_output=True, text=True, env=env, timeout=timeout, check=False, cwd=ROOT
    )


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Api:
    """A tiny HTTP client for the running service."""

    def __init__(self, base: str, token: str) -> None:
        self.base, self.token = base, token

    def call(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        body: bytes | None = None,
        ctype: str | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        request = urllib.request.Request(self.base + path, data=body, method=method)
        if auth:
            request.add_header("Authorization", f"Bearer {self.token}")
        if ctype:
            request.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw, status, headers = response.read(), response.status, dict(response.headers)
        except urllib.error.HTTPError as error:
            raw, status, headers = error.read(), error.code, dict(error.headers)
        headers = {k.lower(): v for k, v in headers.items()}
        try:
            return status, headers, json.loads(raw)
        except ValueError:
            return status, headers, raw.decode()

    def json(self, method: str, path: str, payload: object) -> tuple[int, Any]:
        status, _, data = self.call(
            method, path, body=json.dumps(payload).encode(), ctype="application/json"
        )
        return status, data

    def upload(self, name: str, data: bytes) -> dict[str, Any]:
        boundary = secrets.token_hex(16)
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        body = head + data + f"\r\n--{boundary}--\r\n".encode()
        status, _, accepted = self.call(
            "POST",
            "/api/v1/documents",
            body=body,
            ctype=f"multipart/form-data; boundary={boundary}",
        )
        if status != 202:
            return {"status": f"http-{status}"}
        for _ in range(300):
            task = self.call("GET", accepted["status_url"])[2]
            if task["status"] in ("succeeded", "failed", "cancelled"):
                return task  # type: ignore[no-any-return]
            time.sleep(0.1)
        return {"status": "timeout"}

    def wait_ready(self, seconds: int = 90) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                if self.call("GET", "/ready", auth=False)[0] == 200:
                    return True
            except OSError:
                pass
            time.sleep(0.5)
        return False


def verify_http(api: Api, secret_values: list[str]) -> None:
    """Authentication, ingestion of all four formats, search modes, RAG, revisions, deletion."""
    check(api.call("GET", "/health", auth=False)[2] == {"status": "ok"}, "GET /health")
    check(api.call("GET", "/ready", auth=False)[2] == {"status": "ready"}, "GET /ready")
    status, headers, _ = api.call("GET", "/api/v1/documents", auth=False)
    check(status == 401 and headers.get("cache-control") == "no-store", "401 without a token")
    check(api.call("GET", "/metrics", auth=False)[0] == 401, "/metrics needs the token")
    for name in ("report.pdf", "spec.docx", "handbook.md", "notes.txt"):
        task = api.upload(name, (SAMPLES / name).read_bytes())
        check(task["status"] == "succeeded", f"ingested {name}")
    listing = api.call("GET", "/api/v1/documents")[2]
    check(listing["total"] == 4, "4 documents listed")
    for mode in ("lexical", "vector", "hybrid"):
        code, data = api.json(
            "POST", "/api/v1/search", {"query": "which page covers citations", "mode": mode}
        )
        check(code == 200 and len(data["results"]) > 0, f"{mode} search returns results")
    code, answer = api.json(
        "POST", "/api/v1/query", {"question": "which page covers citations", "mode": "hybrid"}
    )
    pdf = [c for c in answer["citations"] if c["source_uri"].endswith("report.pdf")]
    check(code == 200 and answer["status"] == "answered", "simulated RAG answer")
    check(
        answer["generation"]["simulated"] is True and answer["entailment_verified"] is False,
        "answer labelled simulated; entailment not claimed",
    )
    check(bool(pdf) and pdf[0]["page_start"] == 1, "validated citation carries the PDF page")
    code, refused = api.json(
        "POST", "/api/v1/query", {"question": "what is the capital of australia"}
    )
    check(
        refused["status"] == "insufficient_evidence" and refused["generation"]["invoked"] is False,
        "insufficient evidence: no generation call",
    )
    metrics = api.call("GET", "/metrics")[2]
    check("rag_answers_total" in metrics, "authenticated /metrics")
    check(not any(s in metrics for s in secret_values), "no secret in /metrics")
    # Revision replacement and deletion.
    old = next(d for d in listing["items"] if d["source_uri"].endswith("notes.txt"))
    revised = api.upload(
        "notes.txt", b"Completely different replacement text about glacier meltwater and rivers."
    )
    check(
        revised["status"] == "succeeded"
        and revised["result"]["disposition"] == "updated"
        and revised["result"]["previous_document_id"] == old["document_id"],
        "revision replaced the previous one",
    )
    check(
        api.call("GET", "/api/v1/documents")[2]["total"] == 4,
        "still 4 documents after the revision",
    )
    code, delete_status = (
        0,
        api.call("DELETE", f"/api/v1/documents/{revised['result']['document_id']}")[0],
    )
    check(delete_status == 204, "document deleted (204)")
    check(api.call("GET", "/api/v1/documents")[2]["total"] == 3, "3 documents after deletion")
    check(
        api.call("DELETE", f"/api/v1/documents/{revised['result']['document_id']}")[0] == 404,
        "deleting again is 404",
    )
    del code


def container_checks(compose: list[str], env: dict[str, str], secret_values: list[str]) -> None:
    """Runtime hardening of the application container."""
    cid = sh(*compose, "ps", "-q", "app", env=env).stdout.strip()
    inspect = json.loads(sh("docker", "inspect", cid).stdout)[0]
    host = inspect["HostConfig"]
    check(
        sh(*compose, "exec", "-T", "app", "id", "-u", env=env).stdout.strip() == "10001",
        "runs as uid 10001",
    )
    check(host["ReadonlyRootfs"] is True, "read-only root filesystem")
    write_root = sh(*compose, "exec", "-T", "app", "sh", "-c", "touch /usr/should-fail", env=env)
    check(write_root.returncode != 0, "cannot write outside the tmpfs")
    check(
        sh(
            *compose, "exec", "-T", "app", "sh", "-c", "touch /tmp/ok && rm /tmp/ok", env=env
        ).returncode
        == 0,
        "tmpfs /tmp is writable",
    )
    check(host["CapDrop"] == ["ALL"] and not host.get("CapAdd"), "all capabilities dropped")
    check("no-new-privileges:true" in host["SecurityOpt"], "no-new-privileges")
    check(
        host["Privileged"] is False and host["Memory"] > 0 and host["NanoCpus"] > 0,
        "memory and CPU limits",
    )
    ports = inspect["NetworkSettings"]["Ports"]["8000/tcp"]
    check(all(p["HostIp"] == "127.0.0.1" for p in ports), "API published on loopback only")
    pg = json.loads(
        sh("docker", "inspect", sh(*compose, "ps", "-q", "postgres", env=env).stdout.strip()).stdout
    )[0]
    check(
        not (pg["NetworkSettings"]["Ports"].get("5432/tcp") or []),
        "PostgreSQL port is not published",
    )
    leftovers = sh(
        *compose, "exec", "-T", "app", "sh", "-c", "find /tmp -type f | wc -l", env=env
    ).stdout.strip()
    check(leftovers == "0", f"no temp files left after ingestion (found {leftovers})")
    logs = sh(*compose, "logs", "--no-color", env=env).stdout
    check(not any(s in logs for s in secret_values), "no secret in container logs")
    image_blob = (
        sh("docker", "history", "--no-trunc", IMAGE).stdout
        + sh("docker", "image", "inspect", IMAGE).stdout
    )
    check(not any(s in image_blob for s in secret_values), "no secret in image history or metadata")
    check(
        sh(
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "sh",
            IMAGE,
            "-c",
            "ls /build /src /app 2>/dev/null; which uv gcc pytest 2>/dev/null",
        ).stdout.strip()
        == "",
        "no build tools, sources or dev tools in the image",
    )


def stack_verification() -> None:
    port = free_port()
    password, token = secrets.token_hex(16), secrets.token_hex(24)
    env = {
        **os.environ,
        "RAG_PG_PASSWORD": password,
        "RAG_API_AUTH_TOKEN": token,
        "RAG_API_PORT": str(port),
        "RAG_IMAGE_TAG": "verify",
    }
    compose = ["docker", "compose", "-p", PROJECT]
    api = Api(f"http://127.0.0.1:{port}", token)
    secrets_list = [password, token]
    try:
        sh(*compose, "down", "-v", "--remove-orphans", env=env)
        up = sh(*compose, "up", "-d", "--build", "--wait", env=env)
        check(up.returncode == 0, "docker compose up --build --wait")
        if up.returncode != 0:
            sys.stdout.write(up.stderr[-1500:])
            return
        arch = sh(
            "docker", "image", "inspect", IMAGE, "--format", "{{.Os}}/{{.Architecture}}"
        ).stdout.strip()
        sys.stdout.write(f"info image platform: {arch}\n")
        pg_ok = sh(
            *compose, "exec", "-T", "postgres", "pg_isready", "-U", "rag", "-d", "rag", env=env
        )
        check(pg_ok.returncode == 0, "database healthy")
        migrated = sh(
            *compose,
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "rag",
            "-d",
            "rag",
            "-tAc",
            "select count(*) from schema_migrations",
            env=env,
        ).stdout.strip()
        check(migrated == "1", "migration applied by the explicit migrate service")
        states = {
            s: sh(*compose, "ps", "-a", "--format", "{{.Status}}", s, env=env).stdout
            for s in ("migrate", "app")
        }
        check(
            "Exited (0)" in states["migrate"] and "healthy" in states["app"],
            "migrate exited 0; app healthy",
        )
        verify_http(api, secrets_list)
        container_checks(compose, env, secrets_list)

        # Persistence: restart the app, then recreate every container (the volume is kept).
        sh(*compose, "restart", "app", env=env)
        check(api.wait_ready(), "app ready after restart")
        check(
            api.call("GET", "/api/v1/documents")[2]["total"] == 3,
            "documents survive an app restart",
        )
        down = sh(*compose, "down", env=env)  # NOT -v: the data volume must remain
        check(down.returncode == 0, "docker compose down (volume kept)")
        vols = sh("docker", "volume", "ls", "--format", "{{.Name}}", env=env).stdout.split()
        check("rag_document_pipeline_pgdata" in vols, "database volume still exists")
        up2 = sh(*compose, "up", "-d", "--wait", env=env)
        check(up2.returncode == 0 and api.wait_ready(), "stack recreated on the same volume")
        check(api.call("GET", "/api/v1/documents")[2]["total"] == 3, "documents survive down/up")
        code, answer = api.json(
            "POST", "/api/v1/query", {"question": "which page covers citations"}
        )
        check(
            answer["status"] == "answered" and bool(answer["citations"]),
            "query answers after recreation",
        )

        # Graceful shutdown: SIGTERM, bounded time, clean exit code.
        began = time.monotonic()
        stop = sh(*compose, "stop", "app", env=env)
        elapsed = time.monotonic() - began
        cid = sh(*compose, "ps", "-aq", "app", env=env).stdout.strip()
        exit_code = sh("docker", "inspect", cid, "--format", "{{.State.ExitCode}}").stdout.strip()
        check(
            stop.returncode == 0 and elapsed < 20 and exit_code in ("0", "143"),
            f"graceful shutdown in {elapsed:.1f}s, exit code {exit_code}",
        )
        del code
    finally:
        sh(*compose, "down", "-v", "--remove-orphans", env=env)


def amd64_smoke() -> None:
    """Build and run the image for linux/amd64 (emulated on Apple Silicon): app + memory store."""
    port, token = free_port(), secrets.token_hex(24)
    tag, name, volume = (
        "rag-document-pipeline:verify-amd64",
        f"rag-verify-amd64-{secrets.token_hex(3)}",
        f"rag_verify_tmp_{secrets.token_hex(3)}",
    )
    built = sh("docker", "build", "--platform", "linux/amd64", "-t", tag, ".", timeout=1800)
    check(built.returncode == 0, "image builds for linux/amd64")
    if built.returncode != 0:
        sys.stdout.write(built.stderr[-1500:])
        return
    arch = sh(
        "docker", "image", "inspect", tag, "--format", "{{.Os}}/{{.Architecture}}"
    ).stdout.strip()
    check(arch == "linux/amd64", f"image platform is {arch}")
    try:
        run = sh(
            "docker",
            "run",
            "-d",
            "--platform",
            "linux/amd64",
            "--name",
            name,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "-v",
            f"{volume}:/tmp",
            "-p",
            f"127.0.0.1:{port}:8000",
            "-e",
            f"RAG_API_AUTH_TOKEN={token}",
            tag,
        )
        check(run.returncode == 0, "container starts")
        api = Api(f"http://127.0.0.1:{port}", token)
        check(api.wait_ready(180), "amd64 container ready")
        check(sh("docker", "exec", name, "id", "-u").stdout.strip() == "10001", "amd64: non-root")
        task = api.upload(
            "tides.txt",
            b"Spring tides occur when the sun, moon and earth line up, giving the largest range.",
        )
        check(task["status"] == "succeeded", "amd64: ingestion")
        code, answer = api.json("POST", "/api/v1/query", {"question": "when do spring tides occur"})
        check(answer["status"] == "answered" and answer["citations"], "amd64: validated citations")
        code, refused = api.json(
            "POST", "/api/v1/query", {"question": "what is the capital of australia"}
        )
        check(refused["status"] == "insufficient_evidence", "amd64: abstention")
        sh("docker", "stop", name)
        left = sh(
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "--entrypoint",
            "sh",
            "-v",
            f"{volume}:/t",
            tag,
            "-c",
            "find /t -mindepth 1 | wc -l",
        ).stdout.strip()
        check(left == "0", f"amd64: staging area removed at shutdown (entries left: {left})")
        del code
    finally:
        sh("docker", "rm", "-f", name)
        sh("docker", "volume", "rm", "-f", volume)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amd64-smoke", action="store_true")
    args = parser.parse_args()
    with contextlib.suppress(KeyboardInterrupt):
        amd64_smoke() if args.amd64_smoke else stack_verification()
    sys.stdout.write(f"\n{'FAILED: ' + '; '.join(FAILURES) if FAILURES else 'ALL CHECKS PASSED'}\n")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
