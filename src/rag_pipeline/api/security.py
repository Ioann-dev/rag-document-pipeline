"""Bearer-token verification."""

import hashlib
import hmac

from pydantic import SecretStr


class TokenVerifier:
    """Constant-time bearer-token check.

    Both the presented and the expected token are hashed with SHA-256 first, so
    ``hmac.compare_digest`` always compares equal-length values and the comparison time depends
    on neither the token contents nor their length.
    """

    def __init__(self, token: SecretStr) -> None:
        self._digest = hashlib.sha256(token.get_secret_value().encode("utf-8")).digest()

    def __repr__(self) -> str:
        return "TokenVerifier(<redacted>)"

    def verify(self, presented: str | None) -> bool:
        """Whether ``presented`` equals the configured token."""
        if not presented:
            return False
        candidate = hashlib.sha256(presented.encode("utf-8", errors="replace")).digest()
        return hmac.compare_digest(candidate, self._digest)


def parse_bearer(header: str | None) -> str | None:
    """Extract the token from an ``Authorization: Bearer <token>`` header, else ``None``."""
    if not header:
        return None
    scheme, _, value = header.partition(" ")
    return value.strip() or None if scheme.lower() == "bearer" else None
