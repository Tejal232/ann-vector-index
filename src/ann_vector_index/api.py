"""FastAPI serving layer over the segmented (concurrent) index.

Single container, in-process. The write path and concurrent-read path come from
:mod:`ann_vector_index.segments`; this module is thin HTTP glue + schema
validation. Run with ``uvicorn ann_vector_index.api:app``.
"""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from . import __version__
from .config import Settings
from .schemas import (
    AddRequest,
    AddResponse,
    DeleteRequest,
    DeleteResponse,
    HealthResponse,
    Hit,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from .segments import SegmentedVectorIndex


def create_app(index: SegmentedVectorIndex | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="ann-vector-index", version=__version__)
    app.state.settings = settings
    app.state.index = index or SegmentedVectorIndex(
        dim=settings.dim,
        metric=settings.metric,
        kind=settings.kind,
        flush_threshold=settings.flush_threshold,
        params={"m": settings.m, "ef_construction": settings.ef_construction,
                "ef_search": settings.ef_search, "nlist": settings.nlist, "nprobe": settings.nprobe},
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.post("/vectors", response_model=AddResponse)
    def add(req: AddRequest) -> AddResponse:
        arr = np.asarray(req.vectors, np.float32)
        if arr.ndim != 2 or arr.shape[1] != app.state.settings.dim:
            raise HTTPException(400, f"expected (n, {app.state.settings.dim})")
        ids = None if req.ids is None else np.asarray(req.ids, np.int64)
        assigned = app.state.index.add(arr, ids)
        return AddResponse(added=len(assigned), ids=[int(i) for i in assigned])

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        q = np.asarray(req.query, np.float32)
        if q.shape[0] != app.state.settings.dim:
            raise HTTPException(400, "query dim mismatch")
        ids, dist = app.state.index.search(q, req.k, ef=req.ef, nprobe=req.nprobe)
        hits = [
            Hit(id=int(i), distance=float(d))
            for i, d in zip(ids[0], dist[0], strict=False)
            if i >= 0 and np.isfinite(d)
        ]
        return SearchResponse(hits=hits)

    @app.delete("/vectors", response_model=DeleteResponse)
    def delete(req: DeleteRequest) -> DeleteResponse:
        n = app.state.index.delete(req.ids)
        return DeleteResponse(deleted=n)

    @app.post("/flush")
    def flush() -> JSONResponse:
        sealed = app.state.index.seal()
        return JSONResponse({"sealed": sealed})

    @app.get("/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        s = app.state.index.stats()
        return StatsResponse(
            n=s["sealed_vectors"] + s["growing_vectors"],
            dim=s["dim"], kind=s["kind"], metric=s["metric"], tombstones=s["tombstones"],
        )

    return app


app = create_app()
