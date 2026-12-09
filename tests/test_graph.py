import pytest
from conftest import FakeToolLLM
from langchain_core.messages import AIMessage

from scholarmind.agents.graph import (
    extract_citations,
    is_valid_route,
    parse_json_obj,
    rule_based_next,
)
from scholarmind.agents.runner import run_research
from scholarmind.config import Settings


def tc(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def test_extract_citations_unique_ordered():
    text = "Voir [arXiv:2005.11401] puis arXiv: 2210.03629v2 et encore [arXiv:2005.11401]."
    assert extract_citations(text) == ["2005.11401", "2210.03629"]


def test_parse_json_obj_tolerant():
    assert parse_json_obj('```json\n{"next": "analyst", "reason": "ok"}\n```') == {"next": "analyst", "reason": "ok"}
    assert parse_json_obj("pas de json") is None


def test_rule_based_routing_sequence():
    st = {"question": "q", "trace": []}
    assert rule_based_next(st, 2)[0] == "researcher"
    st["papers"] = [{"arxiv_id": "1"}]
    assert rule_based_next(st, 2)[0] == "analyst"
    st["notes"] = "n"
    assert rule_based_next(st, 2)[0] == "writer"
    st["draft"] = "d"
    assert rule_based_next(st, 2)[0] == "critic"
    st["critique"] = {"approved": False}
    assert rule_based_next(st, 2)[0] == "writer"
    st["revision_count"] = 2
    assert rule_based_next(st, 2)[0] == "FINISH"
    st["critique"] = {"approved": True}
    assert rule_based_next(st, 2)[0] == "FINISH"


def test_invalid_llm_routes_are_rejected():
    st = {"question": "q", "trace": []}
    assert not is_valid_route("writer", st, 2)  # pas de notes
    assert not is_valid_route("FINISH", st, 2)  # pas de brouillon
    assert not is_valid_route("analyst", st, 2)  # pas d'articles
    assert is_valid_route("researcher", st, 2)


@pytest.mark.asyncio
async def test_multi_agent_graph_end_to_end_with_revision(fake_tools):
    llm = FakeToolLLM(
        messages=iter(
            [
                # chercheur
                tc("search_papers", {"query": "retrieval augmented generation"}, 1),
                AIMessage(content="- arXiv:2005.11401 — RAG — article fondateur"),
                # analyste
                tc("ingest_arxiv_paper", {"arxiv_id": "2005.11401"}, 2),
                tc("query_documents", {"query": "RAG architecture"}, 3),
                AIMessage(content="RAG combine un retriever dense et un générateur [arXiv:2005.11401]."),
                # synthétiseur : cite un article inventé -> doit être rejeté par le critique
                AIMessage(content="## Réponse courte\nLe RAG [arXiv:2005.11401] et [arXiv:9999.99999]."),
                AIMessage(content='{"approved": true, "feedback": ""}'),
                # révision
                AIMessage(content="## Réponse courte\nLe RAG combine récupération et génération [arXiv:2005.11401]."),
                AIMessage(content='{"approved": true, "feedback": ""}'),
            ]
        )
    )
    settings = Settings(supervisor_mode="rules", _env_file=None)
    r = await run_research("Qu'est-ce que le RAG ?", "multi", settings=settings, llm=llm, tools=fake_tools)

    assert [p["arxiv_id"] for p in r["papers"]] == ["2005.11401"]
    assert r["revisions"] == 1
    assert r["critique"]["approved"] is True
    assert "9999.99999" not in r["answer"]
    assert any("dense retriever" in c for c in r["retrieval_context"])
    called = [t["name"] for t in r["tools_called"]]
    assert {"search_papers", "ingest_arxiv_paper", "query_documents", "verify_citation"} <= set(called)
    agents = [t["agent"] for t in r["trace"] if t["agent"] != "supervisor"]
    assert agents == ["researcher", "analyst", "writer", "critic", "writer", "critic"]


@pytest.mark.asyncio
async def test_llm_supervisor_falls_back_to_rules_on_bad_decision(fake_tools):
    llm = FakeToolLLM(
        messages=iter(
            [
                AIMessage(content='{"next": "writer", "reason": "invalide : pas de notes"}'),  # rejeté
                tc("search_papers", {"query": "rag"}, 1),
                AIMessage(content="arXiv:2005.11401"),
                AIMessage(content='{"next": "analyst", "reason": "articles trouvés"}'),
                AIMessage(content="notes [arXiv:2005.11401]"),
                AIMessage(content='{"next": "writer", "reason": "ok"}'),
                AIMessage(content="Rapport [arXiv:2005.11401]"),
                AIMessage(content='{"next": "critic", "reason": "ok"}'),
                AIMessage(content='{"approved": true, "feedback": ""}'),
                AIMessage(content='{"next": "FINISH", "reason": "approuvé"}'),
            ]
        )
    )
    settings = Settings(supervisor_mode="llm", _env_file=None)
    r = await run_research("Qu'est-ce que le RAG ?", "multi", settings=settings, llm=llm, tools=fake_tools)
    sources = [t["source"] for t in r["trace"] if t["agent"] == "supervisor"]
    assert sources[0] == "rules-fallback"
    assert sources[1:] == ["llm"] * 4
    assert r["critique"]["approved"]


@pytest.mark.asyncio
async def test_single_agent_baseline(fake_tools):
    llm = FakeToolLLM(
        messages=iter(
            [
                tc("search_papers", {"query": "rag"}, 1),
                AIMessage(content="Le RAG [arXiv:2005.11401]."),
            ]
        )
    )
    r = await run_research(
        "Qu'est-ce que le RAG ?", "single", settings=Settings(_env_file=None), llm=llm, tools=fake_tools
    )
    assert r["papers"][0]["arxiv_id"] == "2005.11401"
    assert r["answer"].startswith("Le RAG")
