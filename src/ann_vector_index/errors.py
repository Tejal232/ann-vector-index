"""Typed exceptions for the vector index."""

from __future__ import annotations


class VectorIndexError(Exception):
    """Base class for all library errors."""


class DimensionMismatchError(VectorIndexError):
    pass


class NotBuiltError(VectorIndexError):
    """Raised when search is attempted before the structure is built."""


class InvalidParameterError(VectorIndexError):
    pass


class PersistenceError(VectorIndexError):
    pass
