"""Shared fixtures: the in-process ASGI client factory is used by API and database tests."""

from tests.api.conftest import make_client

__all__ = ["make_client"]
