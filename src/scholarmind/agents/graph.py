"""Graphe LangGraph multi-agent (pattern superviseur) + baseline agent unique.

     ┌────────────── supervisor ──────────────┐
     ▼          ▼           ▼          ▼       ▼
researcher   analyst     writer     critic   finalize -> END
     └──────────┴───────────┴──────────┘
           (retour au superviseur)
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from scholarmind.agents.mcp_tools import payloads_for, text_of, tool_calls_from, tool_payload
from scholarmind.agents.prompts import (
    ANALYST_PROMPT,
    CRITIC_PROMPT,
    RESEARCHER_PROMPT,
    SINGLE_AGENT_PROMPT,
    SUPERVISOR_PROMPT,
    WRITER_PROMPT,
)
from scholarmind.agents.state import ResearchState
from scholarmind.config import Settings, get_settings

CITATION_RE = re.compile(r"arXiv\s*:\s*(\d{4}\.\d{4,5})", re.IGNORECASE)
WORKERS = ("researcher", "analyst", "writer", "critic")
AGENT_RECURSION_LIMIT = 25


# --------------------------------------------------------------------------- utilitaires


def extract_citations(text: str) -> list[str]:
    """Identifiants arXiv cités dans un texte, uniques et dans l'ordre d'apparition."""
    return list(dict.fromkeys(CITATION_RE.findall(text or "")))


def parse_json_obj(text: str) -> dict | None:
    """Extrait le premier objet JSON d'une réponse de LLM (tolère ```json ... ``` et le texte autour)."""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


async def ask_json(llm: BaseChatModel, system: str, user: str) -> dict | None:
    resp = await llm.ainvoke([SystemMessage(system), HumanMessage(user)])
    return parse_json_obj(text_of(resp.content))


def format_papers(papers: list[dict], summary_chars: int = 500) -> str:
    if not papers:
        return "(aucun article trouvé)"
    return "\n".join(
        f"- arXiv:{p['arxiv_id']} — {p.get('title', '')} ({p.get('published', '')})\n"
        f"  Résumé : {p.get('summary', '')[:summary_chars]}"
        for p in papers
    )


def _agent_runs(state: ResearchState, agent: str) -> int:
    return sum(1 for t in state.get("trace", []) if t.get("agent") == agent)


def _last_agent(state: ResearchState) -> str | None:
    workers = [t["agent"] for t in state.get("trace", []) if t.get("agent") in WORKERS]
    return workers[-1] if workers else None


async def call_tool(tool: BaseTool, **args: Any) -> Any:
    """Appelle directement un outil MCP et renvoie sa donnée (ou None en cas d'erreur)."""
    msg = await tool.ainvoke({"type": "tool_call", "name": tool.name, "args": args, "id": str(uuid.uuid4())})
    if isinstance(msg, ToolMessage) and msg.status == "error":
        return None
    return tool_payload(msg) if isinstance(msg, ToolMessage) else msg


# --------------------------------------------------------------------------- routage


def rule_based_next(state: ResearchState, max_revisions: int) -> tuple[str, str]:
    """Routage déterministe : sert de garde-fou et de solution de repli au superviseur LLM."""
    if not state.get("papers"):
        if _agent_runs(state, "researcher") < 2:
            return "researcher", "aucun article trouvé pour l'instant"
        if not state.get("draft"):
            return "writer", "recherche infructueuse : rédiger une réponse prudente"
    elif not state.get("notes"):
        return "analyst", "articles trouvés mais pas encore analysés"
    if not state.get("draft"):
        return "writer", "notes disponibles, rapport à rédiger"
    critique = state.get("critique")
    if critique is None:
        return "critic", "brouillon à vérifier"
    if critique.get("approved"):
        return "FINISH", "rapport approuvé par le critique"
    if state.get("revision_count", 0) < max_revisions:
        return "writer", "le critique demande des corrections"
    return "FINISH", "nombre maximal de révisions atteint"


def is_valid_route(choice: str, state: ResearchState, max_revisions: int) -> bool:
    """Vérifie les préconditions d'une décision du superviseur LLM."""
    critique = state.get("critique")
    if choice == "researcher":
        return not state.get("notes") and _agent_runs(state, "researcher") < 2
    if choice == "analyst":
        return bool(state.get("papers")) and not state.get("notes")
    if choice == "writer":
        has_input = bool(state.get("notes")) or _agent_runs(state, "researcher") >= 2
        if not state.get("draft"):
            return has_input
        return bool(critique) and not critique.get("approved") and state.get("revision_count", 0) < max_revisions
    if choice == "critic":
        return bool(state.get("draft")) and critique is None
    if choice == "FINISH":
        return bool(state.get("draft")) and critique is not None
    return False


# --------------------------------------------------------------------------- graphe multi-agent


def build_multi_agent_graph(llm: BaseChatModel, tools: dict[str, BaseTool], settings: Settings | None = None):
    s = settings or get_settings()

    researcher_agent = create_agent(
        llm,
        [tools["search_papers"], tools["get_paper"]],
        system_prompt=RESEARCHER_PROMPT.format(max_papers=s.max_papers),
        name="researcher",
    )
    analyst_agent = create_agent(
        llm,
        [tools["ingest_arxiv_paper"], tools["query_documents"]],
        system_prompt=ANALYST_PROMPT,
        name="analyst",
    )

    # ---- superviseur
    async def supervisor(state: ResearchState) -> dict:
        steps = state.get("steps", 0) + 1
        rule_next, rule_reason = rule_based_next(state, s.max_revisions)
        if steps > s.max_supervisor_steps:
            choice, reason, source = "FINISH", "nombre maximal d'étapes atteint", "guardrail"
        elif s.supervisor_mode == "llm":
            status = {
                "question": state["question"],
                "articles_trouves": len(state.get("papers", [])),
                "notes_analyste": bool(state.get("notes")),
                "brouillon": bool(state.get("draft")),
                "critique": state.get("critique")
                and {
                    "approved": state["critique"].get("approved"),
                    "feedback": state["critique"].get("feedback", "")[:300],
                },
                "revisions": state.get("revision_count", 0),
                "revisions_max": s.max_revisions,
                "dernier_agent": _last_agent(state),
            }
            try:
                decision = await ask_json(llm, SUPERVISOR_PROMPT, json.dumps(status, ensure_ascii=False))
            except Exception as exc:  # noqa: BLE001 - rate limit, réseau...
                decision = {"error": str(exc)}
            choice = (decision or {}).get("next")
            if choice in (*WORKERS, "FINISH") and is_valid_route(choice, state, s.max_revisions):
                reason, source = (decision or {}).get("reason", ""), "llm"
            else:
                choice, reason, source = rule_next, f"repli règles ({rule_reason})", "rules-fallback"
        else:
            choice, reason, source = rule_next, rule_reason, "rules"
        return {
            "steps": steps,
            "next_agent": choice,
            "route_reason": reason,
            "trace": [{"agent": "supervisor", "next": choice, "reason": reason, "source": source}],
        }

    # ---- chercheur
    async def researcher(state: ResearchState) -> dict:
        prompt = f"Question : {state['question']}"
        if _agent_runs(state, "researcher") > 0:
            prompt += "\nLa recherche précédente n'a rien donné : reformule avec d'autres mots-clés."
        msgs, final, error = await _run_agent(researcher_agent, prompt)
        found: dict[str, dict] = {}
        for payload in payloads_for(msgs, "search_papers") + payloads_for(msgs, "get_paper"):
            for p in payload if isinstance(payload, list) else [payload]:
                if isinstance(p, dict) and p.get("arxiv_id") and "error" not in p:
                    found.setdefault(p["arxiv_id"], p)
        # priorité aux articles retenus explicitement dans la réponse du chercheur
        chosen = [found[c] for c in extract_citations(final) if c in found]
        chosen += [p for pid, p in found.items() if p not in chosen]
        return {
            "papers": chosen[: s.max_papers],
            "tools_called": tool_calls_from(msgs, "researcher"),
            "trace": [{"agent": "researcher", "output": final, "papers": len(chosen), "error": error}],
        }

    # ---- analyste (RAG)
    async def analyst(state: ResearchState) -> dict:
        papers = state.get("papers", [])
        prompt = f"Question : {state['question']}\n\nArticles :\n{format_papers(papers)}"
        msgs, final, error = await _run_agent(analyst_agent, prompt)
        retrieval = [
            f"[arXiv:{c.get('arxiv_id')}] {c.get('text', '')}"
            for payload in payloads_for(msgs, "query_documents")
            for c in (payload if isinstance(payload, list) else [payload])
            if isinstance(c, dict)
        ]
        if not retrieval:  # repli : les résumés servent de contexte
            retrieval = [f"[arXiv:{p['arxiv_id']}] {p.get('title', '')}. {p.get('summary', '')}" for p in papers]
        return {
            "notes": final or format_papers(papers, summary_chars=900),
            "retrieval_context": list(dict.fromkeys(retrieval)),
            "tools_called": tool_calls_from(msgs, "analyst"),
            "trace": [{"agent": "analyst", "output": final, "passages": len(retrieval), "error": error}],
        }

    # ---- synthétiseur
    async def writer(state: ResearchState) -> dict:
        critique = state.get("critique")
        is_revision = bool(critique) and not critique.get("approved")
        user = (
            f"Question : {state['question']}\n\n"
            f"Articles autorisés :\n{format_papers(state.get('papers', []), 200)}\n\n"
            f"Notes de l'analyste :\n{state.get('notes') or '(aucune)'}"
        )
        if is_revision:
            user += (
                f"\n\nBROUILLON PRÉCÉDENT :\n{state.get('draft', '')}\n\n"
                f"CORRECTIONS DEMANDÉES PAR LE CRITIQUE :\n{critique.get('feedback', '')}\n"
                "Réécris le rapport complet en appliquant ces corrections."
            )
        resp = await llm.ainvoke([SystemMessage(WRITER_PROMPT), HumanMessage(user)])
        draft = text_of(resp.content)
        return {
            "draft": draft,
            "critique": None,  # le nouveau brouillon doit être revérifié
            "revision_count": state.get("revision_count", 0) + (1 if is_revision else 0),
            "trace": [{"agent": "writer", "revision": is_revision, "chars": len(draft)}],
        }

    # ---- critique (vérification des citations via MCP + relecture LLM)
    async def critic(state: ResearchState) -> dict:
        draft = state.get("draft", "")
        sources = {p["arxiv_id"]: p for p in state.get("papers", [])}
        checks, calls = [], []
        for cid in extract_citations(draft):
            in_sources = cid in sources
            result = None
            try:
                result = await call_tool(
                    tools["verify_citation"], arxiv_id=cid, title=sources.get(cid, {}).get("title", "")
                )
                calls.append({"agent": "critic", "name": "verify_citation", "args": {"arxiv_id": cid}})
            except Exception:  # noqa: BLE001
                pass
            exists = result.get("exists") if isinstance(result, dict) else None
            valid = in_sources and exists is not False
            checks.append({"arxiv_id": cid, "in_sources": in_sources, "exists": exists, "valid": valid})
        invalid = [c["arxiv_id"] for c in checks if not c["valid"]]

        if not checks:
            report = "AUCUNE citation [arXiv:<id>] dans le rapport."
        elif invalid:
            report = f"Citations invalides ou hors sources : {', '.join(invalid)}."
        else:
            report = f"Les {len(checks)} citations sont valides."
        try:
            review = await ask_json(
                llm,
                CRITIC_PROMPT.format(citation_report=report),
                f"Question : {state['question']}\n\nNotes :\n{state.get('notes', '')[:4000]}\n\nRapport :\n{draft}",
            )
        except Exception as exc:  # noqa: BLE001
            review = {"approved": True, "feedback": f"relecture LLM indisponible ({exc})"}
        review = review or {"approved": True, "feedback": "réponse du critique illisible"}

        approved = bool(review.get("approved")) and bool(checks) and not invalid
        feedback = str(review.get("feedback", ""))
        if invalid:
            feedback = f"Supprime ou remplace les citations invalides : {', '.join(invalid)}. " + feedback
        if not checks:
            feedback = "Ajoute des citations [arXiv:<id>] issues de la liste d'articles. " + feedback
        critique = {"approved": approved, "feedback": feedback.strip(), "citations": checks}
        return {
            "critique": critique,
            "tools_called": calls,
            "trace": [{"agent": "critic", "approved": approved, "invalid": invalid, "feedback": feedback}],
        }

    # ---- fin
    async def finalize(state: ResearchState) -> dict:
        answer = state.get("draft", "") or "Je n'ai pas pu produire de rapport."
        critique = state.get("critique") or {}
        if critique and not critique.get("approved"):
            answer += f"\n\n> ⚠️ Rapport non entièrement validé par le critique : {critique.get('feedback', '')}"
        return {"final_answer": answer}

    g = StateGraph(ResearchState)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("analyst", analyst)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_node("finalize", finalize)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda st: st["next_agent"],
        {**{w: w for w in WORKERS}, "FINISH": "finalize"},
    )
    for w in WORKERS:
        g.add_edge(w, "supervisor")
    g.add_edge("finalize", END)
    return g.compile(name="scholarmind-multi-agent")


async def _run_agent(agent, prompt: str) -> tuple[list, str, str | None]:
    """Exécute un sous-agent ReAct ; renvoie (messages, texte final, erreur éventuelle)."""
    try:
        res = await agent.ainvoke(
            {"messages": [HumanMessage(prompt)]}, config={"recursion_limit": AGENT_RECURSION_LIMIT}
        )
    except Exception as exc:  # noqa: BLE001 - on ne casse pas tout le graphe pour un sous-agent
        return [], "", f"{type(exc).__name__}: {exc}"
    msgs = res["messages"]
    return msgs, text_of(msgs[-1].content) if msgs else "", None


# --------------------------------------------------------------------------- baseline agent unique


def build_single_agent(llm: BaseChatModel, tools: dict[str, BaseTool]):
    names = ["search_papers", "get_paper", "ingest_arxiv_paper", "query_documents", "verify_citation"]
    return create_agent(
        llm, [tools[n] for n in names], system_prompt=SINGLE_AGENT_PROMPT, name="scholarmind-single-agent"
    )
