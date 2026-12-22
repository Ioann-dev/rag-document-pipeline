# Third-Party Notices

This repository's own source code is © 2026 Ioann Serediuk. All rights reserved.

The package built from this repository contains only that source code; it does **not**
bundle or redistribute the dependencies below. They are installed separately by `uv`
from PyPI under their own licenses, which remain the property of their respective
authors. Versions are those pinned in `uv.lock` at Phase 1.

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

## Development-only dependencies (not distributed)

| Package | Version | License |
| --- | --- | --- |
| pytest | 9.2.0 | MIT |
| pytest-asyncio | 1.5.0 | Apache-2.0 |
| pytest-cov | 7.1.0 | MIT |
| coverage | 7.18.0 | Apache-2.0 |
| mypy | 2.5.0 | MIT |
| ruff | 0.17.8 | MIT |
| pluggy, iniconfig, packaging, pygments, pathspec, mypy-extensions, librt, ast-serialize | see `uv.lock` | MIT / BSD / Apache-2.0 / MPL-2.0 (pathspec) |

If a later phase redistributes any third-party code, its license text and copyright
notice must be added here before release.
