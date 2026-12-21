"""Writer-preferring reader/writer lock for concurrent query serving.

Many readers share the sealed segments; a single writer may append to the
growing segment or trigger a seal. Seal uses the exclusive path so it never
observes a half-written growing segment. Implemented on a ``Condition`` with
counting readers and a waiting-writer flag.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager


class ReadWriteLock:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextmanager
    def read(self):
        with self._cond:
            while self._writer or self._waiting_writers > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self):
        with self._cond:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers > 0:
                    self._cond.wait()
            finally:
                self._waiting_writers -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()

    def snapshot(self) -> dict:
        with self._cond:
            return {"readers": self._readers, "writer": self._writer, "waiting_writers": self._waiting_writers}
