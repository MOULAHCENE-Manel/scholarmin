"""Serveur MCP « rag » : ingestion de PDF arXiv et recherche sémantique (ChromaDB).

Lancement : python -m scholarmind.mcp_servers.rag_server
Transport : streamable-http sur http://0.0.0.0:8002/mcp
Les embeddings utilisent le modèle local par défaut de Chroma (all-MiniLM-L6-v2, ONNX) : gratuit, sans clé.
"""

from __future__ import annotations

import io
import os
import re
from functools import lru_cache

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from scholarmind.mcp_servers.arxiv_server import USER_AGENT, normalize_arxiv_id

COLLECTION = "papers"
MAX_PAGES = int(os.getenv("RAG_MAX_PAGES", "15"))

mcp = FastMCP(
    "rag",
    instructions="Ingestion d'articles PDF et recherche sémantique dans leur contenu.",
    host=os.getenv("MCP_HOST", "0.0.0.0"),
    port=int(os.getenv("MCP_PORT", "8002")),
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@lru_cache
def get_collection():
    import chromadb

    client = chromadb.PersistentClient(path=os.getenv("CHROMA_DIR", "./data/chroma"))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Découpe un texte en morceaux qui se chevauchent, en coupant de préférence sur une fin de phrase."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + chunk_size // 2, end)
            if cut != -1:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = MAX_PAGES) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = reader.pages[:max_pages]
    return "\n".join((p.extract_text() or "") for p in pages)


def _is_ingested(arxiv_id: str) -> int:
    res = get_collection().get(where={"arxiv_id": arxiv_id}, include=[])
    return len(res["ids"])


@mcp.tool()
async def ingest_arxiv_paper(arxiv_id: str, title: str = "") -> dict:
    """Télécharge le PDF d'un article arXiv, le découpe et l'indexe dans la base vectorielle.

    À appeler avant query_documents. Sans effet si l'article est déjà indexé.
    """
    arxiv_id = normalize_arxiv_id(arxiv_id)
    existing = _is_ingested(arxiv_id)
    if existing:
        return {"arxiv_id": arxiv_id, "status": "already_ingested", "chunks": existing}

    async with httpx.AsyncClient(timeout=60, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        resp = await client.get(f"https://arxiv.org/pdf/{arxiv_id}")
    if resp.status_code != 200:
        return {"arxiv_id": arxiv_id, "status": "error", "error": f"HTTP {resp.status_code}"}

    chunks = chunk_text(extract_pdf_text(resp.content))
    if not chunks:
        return {"arxiv_id": arxiv_id, "status": "error", "error": "PDF sans texte extractible"}

    get_collection().add(
        ids=[f"{arxiv_id}::{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"arxiv_id": arxiv_id, "title": title, "chunk": i} for i in range(len(chunks))],
    )
    return {"arxiv_id": arxiv_id, "status": "ingested", "chunks": len(chunks)}


@mcp.tool()
async def query_documents(query: str, arxiv_ids: list[str] | None = None, k: int = 5) -> list[dict]:
    """Recherche sémantique dans les articles indexés.

    Args:
        query: question ou concept à chercher (en anglais de préférence).
        arxiv_ids: limiter la recherche à ces articles (optionnel).
        k: nombre de passages à renvoyer (1-10).
    Returns:
        Passages : arxiv_id, chunk, score (0-1, plus haut = plus pertinent), text.
    """
    col = get_collection()
    if col.count() == 0:
        return []
    where = None
    if arxiv_ids:
        ids = [normalize_arxiv_id(a) for a in arxiv_ids]
        where = {"arxiv_id": ids[0]} if len(ids) == 1 else {"arxiv_id": {"$in": ids}}
    res = col.query(query_texts=[query], n_results=max(1, min(int(k), 10)), where=where)
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True):
        out.append(
            {
                "arxiv_id": meta.get("arxiv_id"),
                "chunk": meta.get("chunk"),
                "score": round(1 - float(dist), 3),
                "text": doc,
            }
        )
    return out


@mcp.tool()
async def list_documents() -> list[str]:
    """Liste les identifiants arXiv des articles déjà indexés."""
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    return sorted({m["arxiv_id"] for m in metas})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
