"""Serveur MCP « arxiv » : recherche d'articles et vérification de citations.

Lancement : python -m scholarmind.mcp_servers.arxiv_server
Transport : streamable-http sur http://0.0.0.0:8001/mcp
"""

from __future__ import annotations

import asyncio
import difflib
import os
import re
import time
from typing import Literal

import feedparser
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
USER_AGENT = "ScholarMind/0.1 (academic research assistant)"

mcp = FastMCP(
    "arxiv",
    instructions="Outils de recherche d'articles scientifiques sur arXiv.",
    host=os.getenv("MCP_HOST", "0.0.0.0"),
    port=int(os.getenv("MCP_PORT", "8001")),
    # Dans Docker le Host est « mcp-arxiv:8001 » : on désactive la protection DNS-rebinding
    # (le serveur n'est exposé que sur le réseau interne docker-compose).
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

# arXiv demande au maximum 1 requête toutes les 3 secondes.
_RATE_LOCK = asyncio.Lock()
_last_call = 0.0
_MIN_INTERVAL = 3.0


def normalize_arxiv_id(raw: str) -> str:
    """'arXiv:2005.11401v4' / 'https://arxiv.org/abs/2005.11401' -> '2005.11401'."""
    m = ARXIV_ID_RE.search(raw or "")
    return m.group(1) if m else (raw or "").strip()


def parse_feed(xml_text: str, summary_chars: int = 900) -> list[dict]:
    """Transforme la réponse Atom de l'API arXiv en liste de dictionnaires simples."""
    feed = feedparser.parse(xml_text)
    papers = []
    for e in feed.entries:
        arxiv_id = normalize_arxiv_id(e.get("id", ""))
        if not arxiv_id or "title" not in e:
            continue
        summary = " ".join(e.get("summary", "").split())
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": " ".join(e.get("title", "").split()),
                "authors": [a.get("name", "") for a in e.get("authors", [])][:6],
                "published": e.get("published", "")[:10],
                "summary": summary[:summary_chars],
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
                "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return papers


def build_query(query: str) -> str:
    """'retrieval augmented generation' -> 'all:retrieval AND all:augmented AND all:generation'."""
    words = re.findall(r"[A-Za-z0-9\-]+", query)
    return " AND ".join(f"all:{w}" for w in words) or "all:*"


def title_similarity(a: str, b: str) -> float:
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())  # noqa: E731
    return round(difflib.SequenceMatcher(None, norm(a), norm(b)).ratio(), 3)


async def _arxiv_get(params: dict) -> str:
    global _last_call
    async with _RATE_LOCK:
        wait = _MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        async with httpx.AsyncClient(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
            resp = await client.get(ARXIV_API, params=params)
        _last_call = time.monotonic()
    resp.raise_for_status()
    return resp.text


@mcp.tool()
async def search_papers(
    query: str,
    max_results: int = 5,
    sort_by: Literal["relevance", "submittedDate"] = "relevance",
) -> list[dict]:
    """Recherche des articles scientifiques sur arXiv.

    Args:
        query: mots-clés en anglais (ex. "retrieval augmented generation").
        max_results: nombre d'articles à renvoyer (1-10).
        sort_by: "relevance" (pertinence) ou "submittedDate" (les plus récents).
    Returns:
        Liste d'articles : arxiv_id, title, authors, published, summary, pdf_url.
    """
    max_results = max(1, min(int(max_results), 10))
    xml_text = await _arxiv_get(
        {
            "search_query": build_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
    )
    return parse_feed(xml_text)


@mcp.tool()
async def get_paper(arxiv_id: str) -> dict:
    """Renvoie les métadonnées complètes (résumé intégral) d'un article arXiv à partir de son identifiant."""
    arxiv_id = normalize_arxiv_id(arxiv_id)
    papers = parse_feed(await _arxiv_get({"id_list": arxiv_id}), summary_chars=4000)
    if not papers:
        return {"arxiv_id": arxiv_id, "error": "article introuvable"}
    return papers[0]


@mcp.tool()
async def verify_citation(arxiv_id: str, title: str = "") -> dict:
    """Vérifie qu'une citation arXiv existe vraiment (anti-hallucination).

    Args:
        arxiv_id: identifiant cité (ex. "2005.11401").
        title: titre attendu (optionnel) pour contrôler la correspondance.
    Returns:
        exists, actual_title, title_similarity (0-1), valid.
    """
    arxiv_id = normalize_arxiv_id(arxiv_id)
    papers = parse_feed(await _arxiv_get({"id_list": arxiv_id}))
    if not papers:
        return {"arxiv_id": arxiv_id, "exists": False, "valid": False, "actual_title": None}
    actual = papers[0]["title"]
    sim = title_similarity(title, actual) if title else None
    return {
        "arxiv_id": arxiv_id,
        "exists": True,
        "actual_title": actual,
        "title_similarity": sim,
        "valid": sim is None or sim >= 0.6,
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
