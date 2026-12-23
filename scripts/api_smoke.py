"""End-to-end smoke test of the installed ``rag-pipeline-api`` console script (stdlib only).

    python scripts/api_smoke.py /path/to/venv/bin/rag-pipeline-api

Starts the real server on a free loopback port with a throwaway token, drives it over HTTP,
checks the security-relevant behaviour and stops it with SIGTERM. No network beyond loopback.
"""

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

TEXT = (
    b"Spring tides occur when the sun, moon and earth line up, giving the largest range.\n\n"
    b"Neap tides occur at the quarter moon, when the pull of the sun and moon is weakest."
)


def call(
    base: str,
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: bytes | None = None,
    content_type: str | None = None,
) -> tuple[int, dict[str, str], Any]:
    request = urllib.request.Request(base + path, data=body, method=method)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    if content_type:
        request.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw, status, headers = (
                response.read(),
                response.status,
                {k.lower(): v for k, v in response.headers.items()},
            )
    except urllib.error.HTTPError as error:
        raw, status, headers = (
            error.read(),
            error.code,
            {k.lower(): v for k, v in error.headers.items()},
        )
    try:
        return status, headers, json.loads(raw)
    except ValueError:
        return status, headers, raw.decode()


def multipart(name: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode()
    return (
        head + data + f"\r\n--{boundary}--\r\n".encode(),
        f"multipart/form-data; boundary={boundary}",
    )


def check(condition: object, message: str) -> None:
    if not condition:
        sys.stderr.write(f"SMOKE FAILURE: {message}\n")
        raise SystemExit(1)
    sys.stdout.write(f"ok  {message}\n")


def run_checks(base: str, token: str) -> None:
    """The HTTP checks, against any running server."""
    check(call(base, "GET", "/health")[2] == {"status": "ok"}, "GET /health")
    status, headers, _ = call(base, "GET", "/api/v1/documents")
    check(status == 401 and headers.get("cache-control") == "no-store", "401 without a token")
    check(call(base, "GET", "/metrics")[0] == 401, "/metrics requires the token")
    body, ctype = multipart("tides.txt", TEXT)
    status, _, accepted = call(
        base, "POST", "/api/v1/documents", token=token, body=body, content_type=ctype
    )
    check(status == 202, "upload accepted (202)")
    for _ in range(100):
        task = call(base, "GET", accepted["status_url"], token=token)[2]
        if task["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    check(task["status"] == "succeeded", "ingestion task succeeded")

    def ask(question: str) -> dict[str, Any]:
        payload = json.dumps({"question": question}).encode()
        result = call(
            base,
            "POST",
            "/api/v1/query",
            token=token,
            body=payload,
            content_type="application/json",
        )
        check(result[0] == 200, f"query {question!r} -> 200")
        return result[2]  # type: ignore[no-any-return]

    answered = ask("when do spring tides occur")
    check(answered["status"] == "answered" and answered["citations"], "answer with citations")
    check(answered["generation"]["simulated"] is True, "answer is labelled simulated")
    check(answered["entailment_verified"] is False, "entailment is not claimed")
    refused = ask("what is the capital of australia")
    check(refused["status"] == "insufficient_evidence", "refusal on unrelated question")
    check(refused["generation"]["invoked"] is False, "no generation call for a refusal")
    text = call(base, "GET", "/metrics", token=token)[2]
    check("rag_answers_total" in text and token not in text, "metrics exposed, no secrets")


def main() -> int:
    """Start ``EXECUTABLE`` and check it, or check a running server with ``--url URL TOKEN``."""
    if sys.argv[1] == "--url":
        wait_ready(sys.argv[2])
        run_checks(sys.argv[2], sys.argv[3])
        return 0
    executable = sys.argv[1]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token = secrets.token_hex(24)
    env = {
        **os.environ,
        "RAG_API_AUTH_TOKEN": token,
        "RAG_API_PORT": str(port),
        "RAG_CHUNK_STRATEGY": "paragraph",
        "RAG_CHUNK_SIZE": "400",
    }
    server = subprocess.Popen([executable], env=env, stderr=subprocess.PIPE, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base)
        run_checks(base, token)
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
    check(server.returncode in (0, -signal.SIGTERM), "server stopped cleanly on SIGTERM")
    return 0


def wait_ready(base: str, attempts: int = 150) -> None:
    """Block until ``/ready`` answers 200."""
    for _ in range(attempts):
        try:
            if call(base, "GET", "/ready")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    check(False, "server became ready")


if __name__ == "__main__":
    raise SystemExit(main())
