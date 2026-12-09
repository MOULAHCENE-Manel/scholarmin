import json
import os
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
# Les tests ne doivent jamais envoyer de traces à LangSmith, même si le .env l'active :
# on force les variables AVANT tout import (DeepEval recharge le .env à son import, d'où DEEPEVAL_DISABLE_DOTENV).
for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"


class FakeToolLLM(GenericFakeChatModel):
    """Faux LLM scripté qui accepte bind_tools (pour tester le graphe sans clé API)."""

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002
        return self


PAPER = {
    "arxiv_id": "2005.11401",
    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "authors": ["Patrick Lewis"],
    "published": "2020-05-22",
    "summary": "We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG).",
    "pdf_url": "https://arxiv.org/pdf/2005.11401",
    "abs_url": "https://arxiv.org/abs/2005.11401",
}


@pytest.fixture
def fake_tools():
    @tool
    def search_papers(query: str, max_results: int = 5) -> str:
        """Recherche arXiv (fausse)."""
        return json.dumps([PAPER])

    @tool
    def get_paper(arxiv_id: str) -> str:
        """Détails (faux)."""
        return json.dumps(PAPER)

    @tool
    def ingest_arxiv_paper(arxiv_id: str, title: str = "") -> str:
        """Ingestion (fausse)."""
        return json.dumps({"arxiv_id": arxiv_id, "status": "ingested", "chunks": 3})

    @tool
    def query_documents(query: str, arxiv_ids: list[str] | None = None, k: int = 5) -> str:
        """RAG (faux)."""
        return json.dumps(
            [
                {
                    "arxiv_id": "2005.11401",
                    "chunk": 0,
                    "score": 0.9,
                    "text": "RAG combines a parametric seq2seq model with a dense retriever.",
                }
            ]
        )

    @tool
    def verify_citation(arxiv_id: str, title: str = "") -> str:
        """Vérification (fausse)."""
        return json.dumps({"arxiv_id": arxiv_id, "exists": arxiv_id == "2005.11401"})

    tools = [search_papers, get_paper, ingest_arxiv_paper, query_documents, verify_citation]
    return {t.name: t for t in tools}
