"""Pydantic request/response schemas for the HTTP service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AddRequest(BaseModel):
    vectors: list[list[float]] = Field(..., description="shape (n, dim)")
    ids: list[int] | None = Field(default=None, description="optional external ids")


class AddResponse(BaseModel):
    added: int
    ids: list[int]


class SearchRequest(BaseModel):
    query: list[float] = Field(..., description="shape (dim,)")
    k: int = Field(default=10, ge=1, le=1000)
    ef: int | None = Field(default=None, description="HNSW beam width")
    nprobe: int | None = Field(default=None, description="IVF cells to probe")


class Hit(BaseModel):
    id: int
    distance: float


class SearchResponse(BaseModel):
    hits: list[Hit]


class DeleteRequest(BaseModel):
    ids: list[int]


class DeleteResponse(BaseModel):
    deleted: int


class StatsResponse(BaseModel):
    n: int
    dim: int
    kind: str
    metric: str
    tombstones: int


class HealthResponse(BaseModel):
    status: str
    version: str
