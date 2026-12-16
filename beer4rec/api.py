import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from threadpoolctl import threadpool_limits

from beer4rec.recommender import Recommender

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    started = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        app.state.engine = Recommender(os.getenv("BEER4REC_MODEL_DIR", "models/serving"))
        logger.info("Artifacts loaded in %.2f s", time.perf_counter() - started)
        yield


app = FastAPI(title="beer4rec", lifespan=lifespan)


class Beer(BaseModel):
    beer_id: int
    name: str
    style: str
    abv: float | None
    score: float


class Recommendations(BaseModel):
    user_id: int
    mode: str
    version: str
    items: list[Beer]


@app.get("/health")
def health():
    return {"status": "ok", "version": app.state.engine.manifest["version"]}


@app.get("/recommendations", response_model=Recommendations)
def recommendations(
    user_id: Annotated[int, Query(ge=0)],
    k: Annotated[int, Query(ge=1, le=20)] = 10,
    style: str | None = None,
    abv_min: Annotated[float | None, Query(ge=0, le=100)] = None,
    abv_max: Annotated[float | None, Query(ge=0, le=100)] = None,
):
    if abv_min is not None and abv_max is not None and abv_min > abv_max:
        raise HTTPException(422, "abv_min должен быть не больше abv_max")
    return app.state.engine.recommend(user_id, k, style, abv_min, abv_max)
