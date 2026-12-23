"""Shared fixtures: the in-process ASGI client factory is used by API, security and DB tests."""

from tests.api.conftest import api, make_client

__all__ = ["api", "make_client"]
