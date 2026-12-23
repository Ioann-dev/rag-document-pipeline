"""``rag-pipeline-api``: run the reference API with secure, loopback-only defaults."""

import argparse
import ipaddress
import sys
from collections.abc import Sequence

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.infrastructure.config import Settings, load_settings


def is_loopback(host: str) -> bool:
    """Whether ``host`` is ``localhost`` or a loopback IP literal."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_bind(settings: Settings) -> None:
    """Refuse to listen on a non-loopback interface unless that was explicitly allowed."""
    if not is_loopback(settings.api_host) and not settings.api_allow_non_loopback:
        raise PipelineException.of(
            ErrorCode.CONFIGURATION,
            PipelineStage.CONFIG,
            f"refusing to bind to non-loopback host {settings.api_host!r}; this API is a "
            "single-tenant reference app. Set RAG_API_ALLOW_NON_LOOPBACK=true only behind a "
            "TLS-terminating, access-controlled proxy.",
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point; the bearer token comes from ``RAG_API_AUTH_TOKEN`` only."""
    parser = argparse.ArgumentParser(prog="rag-pipeline-api", description=__doc__)
    parser.add_argument("--host", help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default 8000)")
    parser.add_argument(
        "--docs", action="store_true", help="serve Swagger UI and the OpenAPI schema"
    )
    args = parser.parse_args(argv)
    try:
        overrides = {
            key: value
            for key, value in {
                "api_host": args.host,
                "api_port": args.port,
                "api_enable_docs": True if args.docs else None,
            }.items()
            if value is not None
        }
        settings = load_settings(**overrides)
        check_bind(settings)
        import uvicorn  # noqa: PLC0415 - optional dependency

        from rag_pipeline.api import create_app  # noqa: PLC0415

        app = create_app(settings)
        if settings.api_log_json:
            from rag_pipeline.observability import configure_logging  # noqa: PLC0415

            configure_logging("INFO")
    except PipelineException as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError:
        print("error: the API needs the extra: pip install 'rag-document-pipeline[api]'",
              file=sys.stderr)  # fmt: skip
        return 1
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level="warning",
        access_log=False,
        server_header=False,
        proxy_headers=False,
        timeout_graceful_shutdown=int(settings.api_shutdown_grace_seconds),
    )
    return 0
