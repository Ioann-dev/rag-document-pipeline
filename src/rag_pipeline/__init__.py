"""rag-document-pipeline: an engineering reference architecture for document RAG.

Copyright (c) 2026 Ioann Serediuk. All rights reserved; no license is granted.
"""

from importlib.metadata import PackageNotFoundError, version

try:  # the single source of truth is ``version`` in pyproject.toml
    __version__ = version("rag-document-pipeline")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = ["__version__"]
