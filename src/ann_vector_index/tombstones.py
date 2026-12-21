"""Delete / tombstone handling.

ANN graphs (HNSW) and inverted lists (IVF) are not cheap to mutate in place, so
deletes are logical: the id is added to a tombstone set and filtered out of
results at query time. A *compaction* on segment seal physically drops
tombstoned rows before building the next immutable segment, bounding the wasted
scan work to one segment lifetime.
"""

from __future__ import annotations

import threading


class Tombstones:
    def __init__(self) -> None:
        self._ids: set[int] = set()
        self._lock = threading.Lock()

    def add(self, ids) -> int:
        if isinstance(ids, int):
            ids = [ids]
        with self._lock:
            before = len(self._ids)
            self._ids.update(int(i) for i in ids)
            return len(self._ids) - before

    def is_deleted(self, i: int) -> bool:
        return int(i) in self._ids

    def filter(self, ids):
        import numpy as np

        arr = np.asarray(ids)
        keep = np.asarray([not self.is_deleted(int(x)) for x in arr.ravel()]).reshape(arr.shape)
        return arr, keep

    @property
    def count(self) -> int:
        return len(self._ids)

    def as_set(self) -> set[int]:
        return set(self._ids)

    def clear(self) -> None:
        with self._lock:
            self._ids = set()
