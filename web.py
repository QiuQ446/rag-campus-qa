# -*- coding: utf-8 -*-
"""校规问答 Web 服务"""
import logging
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag import ask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI()


class AskRequest(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_api(req: AskRequest):
    t0 = time.time()
    answer, sources = ask(req.question)
    cost = (time.time() - t0) * 1000
    logger.info(f"Q: {req.question} | {cost:.0f}ms | {len(sources)} 条出处")
    return {"answer": answer, "sources": sources, "cost_ms": round(cost)}
