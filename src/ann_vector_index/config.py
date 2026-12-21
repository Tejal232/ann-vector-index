"""Runtime configuration sourced from the environment (.env in Docker)."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class Settings(BaseModel):
    dim: int = Field(default=128)
    metric: str = Field(default="l2")
    kind: str = Field(default="hnsw")
    m: int = Field(default=16)
    ef_construction: int = Field(default=100)
    ef_search: int = Field(default=64)
    nlist: int = Field(default=64)
    nprobe: int = Field(default=4)
    flush_threshold: int = Field(default=1024)
    index_path: str = Field(default="/data/index")
    log_level: str = Field(default="INFO")

    @classmethod
    def from_env(cls, prefix: str = "ANNIDX_") -> "Settings":
        mapping = {
            "dim": int, "metric": str, "kind": str, "m": int,
            "ef_construction": int, "ef_search": int, "nlist": int,
            "nprobe": int, "flush_threshold": int, "index_path": str, "log_level": str,
        }
        vals = {}
        for name, caster in mapping.items():
            env = os.getenv(prefix + name.upper())
            if env is not None:
                vals[name] = caster(env)
        return cls(**vals)
