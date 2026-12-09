"""API REST FastAPI exposant le système multi-agent."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scholarmind.agents.mcp_tools import load_mcp_tools
from scholarmind.agents.runner import run_research
from scholarmind.config import get_settings
from scholarmind.llm import model_label

log = logging.getLogger("scholarmind.api")
app = FastAPI(title="ScholarMind API", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    mode: Literal["multi", "single"] = "multi"


@app.get("/health")
async def health() -> dict:
    s = get_settings()
    try:
        tools = sorted(await load_mcp_tools(s))
        mcp_ok = True
    except Exception as exc:  # noqa: BLE001
        log.warning("MCP injoignable : %s", exc)
        tools, mcp_ok = [], False
    return {"status": "ok" if mcp_ok else "degraded", "model": model_label(s), "mcp_tools": tools}


@app.post("/ask")
async def ask(req: AskRequest) -> dict:
    try:
        return await run_research(req.question, req.mode)
    except Exception as exc:
        log.exception("Échec de l'exécution")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
