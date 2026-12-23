# Third-Party Notices

This repository's own source code is © 2026 Ioann Serediuk. All rights reserved.

The package built from this repository contains only that source code; it does **not**
bundle or redistribute the dependencies below. They are installed separately by `uv`
from PyPI under their own licenses, which remain the property of their respective
authors. Versions are those pinned in `uv.lock` at release 1.0.0.

## Runtime dependencies

| Package | Version | License |
| --- | --- | --- |
| pydantic | 2.14.4 | MIT |
| pydantic-core | 2.50.5 | MIT |
| pydantic-settings | 2.16.4 | MIT |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| annotated-types | 0.8.0 | MIT |
| typing-extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |

## Optional runtime dependencies (extras `pdf`, `docx`, `documents`)

Installed only when requested; never bundled in this package.

| Package | Version | License | Extra |
| --- | --- | --- | --- |
| pypdf | 7.4.2 | BSD-3-Clause | `pdf` |
| python-docx | 1.2.0 | MIT | `docx` |
| lxml (dependency of python-docx) | 6.2.1 | BSD-3-Clause | `docx` |

`lxml` wheels bundle libxml2/libxslt (MIT) and other components under their own licenses;
consult the lxml distribution metadata if you redistribute an environment containing it.

## Optional runtime dependencies (extras `postgres`, `openai`)

| Package | Version | License | Extra |
| --- | --- | --- | --- |
| psycopg | 3.3.10 | LGPL-3.0-only | `postgres` |
| psycopg-binary | 3.3.10 | LGPL-3.0-only | `postgres` |
| psycopg-pool | 3.3.4 | LGPL-3.0-only | `postgres` |
| openai | 3.74.1 | Apache-2.0 | `openai` |
| httpx2 | 2.18.1 | BSD-3-Clause | `openai` |
| httpcore2 | 2.18.1 | BSD-3-Clause | `openai` |
| h11 | 0.16.0 | MIT | `openai` |
| anyio | 4.16.0 | MIT | `openai` |
| idna | 3.22 | BSD-3-Clause | `openai` |
| sniffio | 1.3.1 | MIT OR Apache-2.0 | `openai` |
| jiter | 0.21.0 | MIT | `openai` |
| truststore | 0.10.5 | MIT | `openai` |

`psycopg` is licensed under the GNU LGPL v3. This repository does not bundle or modify it; it is
installed separately by the user and used through its public API as a dynamically imported
library. If you redistribute an environment containing psycopg, you must comply with the LGPL
(provide its license text and source, and allow relinking/replacement).

## Optional runtime dependencies (extras `anthropic`, `api`)

| Package | Version | License | Extra |
| --- | --- | --- | --- |
| anthropic | 2.24.0 | Apache-2.0 | `anthropic` |
| docstring-parser (dependency of anthropic) | 0.18.0 | MIT | `anthropic` |
| opentelemetry-api (dependency of anthropic and fastapi) | 1.46.2 | Apache-2.0 | `anthropic`, `api` |
| fastapi | 0.168.4 | MIT | `api` |
| starlette | 1.11.2 | BSD-3-Clause | `api` |
| annotated-doc (dependency of fastapi) | 0.0.7 | MIT | `api` |
| uvicorn | 0.58.0 | BSD-3-Clause | `api` |
| click (dependency of uvicorn) | 8.5.1 | BSD-3-Clause | `api` |
| h11 (dependency of uvicorn) | 0.16.0 | MIT | `api` |
| python-multipart | 0.0.37 | Apache-2.0 | `api` |

`httpx` 0.29.0 (BSD-3-Clause) and `httpcore` 1.0.9 (BSD-3-Clause) are used only by the test-suite
(ASGI test client) and are *development* dependencies. `openai` (Apache-2.0, extra `openai`) now
also powers the optional Responses API generation provider. No SDK code or model is bundled.

## Security tooling (development and CI only; not distributed)

Python packages in the `dev` dependency group, used by the `Security` workflow and locally:

| Package | Version | License | Role |
| --- | --- | --- | --- |
| bandit | 1.9.4 | Apache-2.0 | static security analysis |
| pip-audit | 2.10.1 | Apache-2.0 | dependency vulnerability audit |
| boolean-py | 5.0 | BSD-2-Clause | pip-audit dependency |
| cachecontrol | 0.15.0 | Apache-2.0 | pip-audit dependency |
| charset-normalizer | 3.5.3 | MIT | requests dependency |
| cyclonedx-python-lib | 11.14.0 | Apache-2.0 | pip-audit dependency |
| defusedxml | 0.7.1 | PSF-2.0 | pip-audit dependency |
| filelock | 4.7.0 | MIT | cachecontrol dependency |
| license-expression | 30.4.4 | Apache-2.0 | cyclonedx dependency |
| markdown-it-py | 4.4.0 | MIT | rich dependency |
| mdurl | 0.1.2 | MIT | markdown-it-py dependency |
| msgpack | 1.2.4 | Apache-2.0 | cachecontrol dependency |
| packageurl-python | 0.17.6 | MIT | cyclonedx dependency |
| pip | 26.3.1 | MIT | pip-audit dependency |
| pip-api | 0.0.35 | Apache-2.0 | pip-audit dependency |
| pip-requirements-parser | 32.0.1 | MIT | pip-audit dependency |
| platformdirs | 4.16.0 | MIT | pip-audit dependency |
| py-serializable | 2.2.0 | Apache-2.0 | cyclonedx dependency |
| pyparsing | 3.3.4 | MIT | pip-requirements-parser dependency |
| pyyaml | 6.0.5 | MIT | bandit dependency; also used by the container-config tests |
| requests | 2.34.2 | Apache-2.0 | pip-audit dependency |
| rich | 15.0.0 | MIT | bandit dependency |
| sortedcontainers | 2.4.0 | Apache-2.0 | cyclonedx dependency |
| stevedore | 5.10.0 | Apache-2.0 | bandit dependency |
| tomli | 2.5.0 | MIT | pip-audit dependency |
| tomli-w | 1.2.0 | MIT | pip-audit dependency |
| urllib3 | 2.8.1 | MIT | requests dependency |

Programs downloaded by CI at run time (checksum-verified; never bundled in this repository):
gitleaks 8.30.1 (MIT) and actionlint 1.7.12 (MIT).

GitHub Actions referenced by full commit SHA: `actions/checkout` (MIT), `astral-sh/setup-uv`
(MIT), `actions/upload-artifact` (MIT) and `github/codeql-action` (MIT). They run on GitHub's
infrastructure and are not part of any distribution of this project.

## Container images (built or pulled locally; not distributed with this repository)

| Image | Role | Licenses |
| --- | --- | --- |
| `python:3.12-slim-trixie` (pinned by digest) | base of the application image | Python: PSF-2.0; Debian packages under their individual licenses (see `/usr/share/doc/*/copyright` inside the image) |
| `ghcr.io/astral-sh/uv:0.13.15` (pinned by digest) | build stage only; not present in the runtime image | MIT or Apache-2.0 |
| `pgvector/pgvector:pg16` (pinned by digest) | PostgreSQL 16 with pgvector for `compose.yaml` and `docker/compose.pgvector.yaml` | PostgreSQL License (PostgreSQL and pgvector); Debian packages as above |
| `aquasec/trivy` (pinned by digest, run manually for the scan in `docs/docker.md`) | vulnerability scanner; not part of the project | Apache-2.0 |

The application image contains this project plus the Python packages listed in the sections above
for the extras `api`, `postgres`, `pdf` and `docx` (and `openai`/`anthropic` only if built with them).
Docker pulls and builds these on the user's machine; nothing third-party is redistributed here.

## Development-only dependencies (not distributed)

| Package | Version | License |
| --- | --- | --- |
| httpx | 0.29.0 | BSD-3-Clause |
| types-pyyaml | 6.0.12.20261223 | Apache-2.0 |
| pytest | 9.2.0 | MIT |
| pytest-asyncio | 1.5.0 | Apache-2.0 |
| pytest-cov | 7.1.0 | MIT |
| coverage | 7.18.0 | Apache-2.0 |
| mypy | 2.5.0 | MIT |
| ruff | 0.17.8 | MIT |
| pluggy, iniconfig, packaging, pygments, pathspec, mypy-extensions, librt, ast-serialize | see `uv.lock` | MIT / BSD / Apache-2.0 / MPL-2.0 (pathspec) |

If this project ever redistributes any third-party code, its license text and copyright
notice must be added here before release.

## Test and example documents

All PDF, DOCX, Markdown and text files in `examples/` and the fixtures generated by
`tests/builders.py` are original synthetic content written for this repository. No third-party
documents, datasets or models are included, and none are downloaded.
