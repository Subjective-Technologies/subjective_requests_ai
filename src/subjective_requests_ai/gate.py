"""One Claude call at a time, and one call for an identical request.

The cache stores the reply text only. The key is a hash of the prompt.
A repeated prompt waits for the call already in flight instead of starting another.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict

CACHE_TTL_SECONDS = 600
MAX_CACHE_ENTRIES = 32
MAX_WAITERS = 8
WAITER_TIMEOUT_SECONDS = 150


class GateBusy(Exception):
    """The single Claude slot is full. The caller must wait and try once."""


class _Flight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: tuple[str, str] | None = None
        self.error: BaseException | None = None


class Gate:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._upstream = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, tuple[str, str]]] = OrderedDict()
        self._inflight: dict[str, _Flight] = {}
        self._waiters = 0

    def execute(self, key: str, fn, *, cacheable=None) -> tuple[str, str]:
        with self._mu:
            cached = self._fresh(key)
            if cached is not None:
                return cached
            flight = self._inflight.get(key)
            owner = flight is None
            if self._waiters >= MAX_WAITERS:
                raise GateBusy()
            if owner:
                flight = _Flight()
                self._inflight[key] = flight
            self._waiters += 1
        assert flight is not None
        if not owner:
            return self._join(key, flight)
        try:
            with self._upstream:
                with self._mu:
                    cached = self._fresh(key)
                result = cached if cached is not None else fn()
                if cached is None and (cacheable is None or cacheable(result[0])):
                    with self._mu:
                        self._store(key, result)
            flight.result = result
            return result
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            flight.done.set()
            with self._mu:
                self._inflight.pop(key, None)
                self._waiters -= 1

    def _join(self, key: str, flight: _Flight) -> tuple[str, str]:
        try:
            if not flight.done.wait(WAITER_TIMEOUT_SECONDS):
                raise GateBusy()
            if flight.error is not None:
                raise flight.error
            if flight.result is None:
                raise GateBusy()
            return flight.result
        finally:
            with self._mu:
                self._waiters -= 1

    def _fresh(self, key: str) -> tuple[str, str] | None:
        item = self._cache.get(key)
        if item is None:
            return None
        expires, result = item
        if expires <= time.monotonic():
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return result

    def _store(self, key: str, result: tuple[str, str]) -> None:
        self._cache[key] = (time.monotonic() + CACHE_TTL_SECONDS, result)
        self._cache.move_to_end(key)
        while len(self._cache) > MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)


def request_key(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


gate = Gate()
