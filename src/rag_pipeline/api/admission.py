"""Admission control: per-peer rate limiting, authentication-failure lockout, peer identity.

All tables are **bounded** (least-recently-used eviction) so an attacker cannot grow memory by
varying the source address, and every decision is deterministic given an injected clock.

Peer identity is the socket address by default. ``X-Forwarded-For`` is honoured only when the
operator declares how many trusted proxies sit in front (``api_trusted_proxy_hops > 0``); the
client address is then taken from the right (``hops``-th entry), because everything to its left
is client-controlled and can be forged. Anything that is not a valid IP address is ignored.
"""

import ipaddress
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

Clock = Callable[[], float]
UNKNOWN_PEER = "unknown"


def peer_of(client: tuple[str, int] | None, headers: Mapping[str, str], trusted_hops: int) -> str:
    """The identity used for rate limiting: a normalised IP address string."""
    socket_peer = _normalise(client[0]) if client else None
    if trusted_hops > 0:
        parts = [p.strip() for p in headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= trusted_hops:
            candidate = _normalise(parts[-trusted_hops])
            if candidate is not None:
                return candidate
    return socket_peer or UNKNOWN_PEER


def _normalise(value: str) -> str | None:
    """One canonical string per address, independent of Python version and input spelling.

    ``str()`` of an IPv4-mapped IPv6 address differs between CPython patch releases
    (``::ffff:1.2.3.4`` versus ``::ffff:102:304``), and a scope id (``fe80::1%eth0``) is part of
    the text. Rebuilding the address from its packed bytes drops the scope, and an IPv4-mapped
    address is reported as the IPv4 address it denotes, so every spelling of one host shares one
    rate-limit and lockout identity.
    """
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address):
        address = ipaddress.IPv6Address(address.packed)
        mapped = address.ipv4_mapped
        if mapped is not None:
            return str(mapped)
    return str(address)


@dataclass(slots=True)
class _Bucket:
    tokens: float
    stamp: float


class RateLimiter:
    """Token bucket per peer: ``rate_per_minute`` sustained, ``burst`` instantaneous."""

    def __init__(
        self,
        *,
        rate_per_minute: int,
        burst: int,
        max_peers: int,
        clock: Clock = time.monotonic,
    ) -> None:
        if rate_per_minute < 0 or burst < 1 or max_peers < 1:
            msg = "rate must be >= 0, burst >= 1, max_peers >= 1"
            raise ValueError(msg)
        self._rate = rate_per_minute / 60.0
        self._burst = float(burst)
        self._max = max_peers
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()

    @property
    def enabled(self) -> bool:
        """Whether limiting is active (a rate of zero disables it)."""
        return self._rate > 0

    def __len__(self) -> int:
        return len(self._buckets)

    def check(self, peer: str) -> float | None:
        """``None`` if allowed (and one token consumed), else seconds until a token is free."""
        if not self.enabled:
            return None
        now = self._clock()
        bucket = self._buckets.get(peer)
        if bucket is None:
            bucket = _Bucket(self._burst, now)
            self._buckets[peer] = bucket
            while len(self._buckets) > self._max:
                self._buckets.popitem(last=False)
        else:
            bucket.tokens = min(self._burst, bucket.tokens + (now - bucket.stamp) * self._rate)
            bucket.stamp = now
            self._buckets.move_to_end(peer)
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return None
        return (1.0 - bucket.tokens) / self._rate


class AuthLockout:
    """Locks a peer out after ``max_failures`` bad tokens within ``window`` seconds."""

    def __init__(
        self,
        *,
        max_failures: int,
        window_seconds: float,
        lockout_seconds: float,
        max_peers: int,
        clock: Clock = time.monotonic,
    ) -> None:
        if max_failures < 1 or window_seconds <= 0 or lockout_seconds <= 0 or max_peers < 1:
            msg = "failures, window, lockout and max_peers must be positive"
            raise ValueError(msg)
        self._max_failures = max_failures
        self._window = window_seconds
        self._lockout = lockout_seconds
        self._max = max_peers
        self._clock = clock
        # peer -> (failure timestamps, locked_until)
        self._state: OrderedDict[str, tuple[list[float], float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._state)

    def retry_after(self, peer: str) -> float | None:
        """Seconds the peer must still wait, or ``None`` if it may authenticate."""
        entry = self._state.get(peer)
        if entry is None:
            return None
        remaining = entry[1] - self._clock()
        return remaining if remaining > 0 else None

    def failure(self, peer: str) -> None:
        """Record a failed attempt; lock the peer once the limit is reached."""
        now = self._clock()
        stamps, locked_until = self._state.get(peer, ([], 0.0))
        stamps = [t for t in stamps if now - t < self._window]
        stamps.append(now)
        if len(stamps) >= self._max_failures:
            locked_until, stamps = now + self._lockout, []
        self._state[peer] = (stamps, locked_until)
        self._state.move_to_end(peer)
        while len(self._state) > self._max:
            self._state.popitem(last=False)

    def success(self, peer: str) -> None:
        """A valid token clears the peer's failure history."""
        self._state.pop(peer, None)
