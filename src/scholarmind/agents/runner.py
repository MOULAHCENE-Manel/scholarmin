"""Point d'entrée unique pour exécuter le système (multi-agent ou agent unique), tracé dans LangSmith.

CLI : python -m scholarmind.agents.runner "Qu'est-ce que le RAG ?" --mode multi
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from scholarmind.agents.graph import build_multi_agent_graph, build_single_agent
from scholarmind.agents.mcp_tools import load_mcp_tools, payloads_for, text_of, tool_calls_from
from scholarmind.config import Settings, get_settings
from scholarmind.llm import get_llm, model_label

Mode = Literal["multi", "single"]


async def run_research(
    question: str,
    mode: Mode = "multi",
    *,
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    tools: dict[str, BaseTool] | None = None,
) -> dict:
    s = settings or get_settings()
    llm = llm or get_llm(settings=s)
    tools = tools or await load_mcp_tools(s)
    label = model_label(s)
    # Ces métadonnées apparaissent dans LangSmith (filtrage par mode / modèle).
    config = {
        "run_name": f"scholarmind-{mode}",
        "tags": [f"mode:{mode}", f"model:{label}"],
        "metadata": {"mode": mode, "model": label, "supervisor_mode": s.supervisor_mode},
        "recursion_limit": 80,
    }
    t0 = time.perf_counter()

    if mode == "multi":
        graph = build_multi_agent_graph(llm, tools, s)
        out = await graph.ainvoke(
            {"question": question, "revision_count": 0, "steps": 0, "tools_called": [], "trace": []},
            config=config,
        )
        result = {
            "answer": out.get("final_answer", ""),
            "papers": out.get("papers", []),
            "retrieval_context": out.get("retrieval_context", []),
            "tools_called": out.get("tools_called", []),
            "critique": out.get("critique"),
            "trace": out.get("trace", []),
            "steps": out.get("steps", 0),
            "revisions": out.get("revision_count", 0),
        }
    else:
        agent = build_single_agent(llm, tools)
        out = await agent.ainvoke({"messages": [HumanMessage(question)]}, config=config)
        msgs = out["messages"]
        papers = {}
        for payload in payloads_for(msgs, "search_papers") + payloads_for(msgs, "get_paper"):
            for p in payload if isinstance(payload, list) else [payload]:
                if isinstance(p, dict) and p.get("arxiv_id") and "error" not in p:
                    papers.setdefault(p["arxiv_id"], p)
        retrieval = [
            f"[arXiv:{c.get('arxiv_id')}] {c.get('text', '')}"
            for payload in payloads_for(msgs, "query_documents")
            for c in (payload if isinstance(payload, list) else [payload])
            if isinstance(c, dict)
        ] or [f"[arXiv:{p['arxiv_id']}] {p.get('title', '')}. {p.get('summary', '')}" for p in papers.values()]
        result = {
            "answer": text_of(msgs[-1].content),
            "papers": list(papers.values()),
            "retrieval_context": retrieval,
            "tools_called": tool_calls_from(msgs, "single"),
            "critique": None,
            "trace": [],
            "steps": len(msgs),
            "revisions": 0,
        }

    result.update(question=question, mode=mode, model=label, latency_s=round(time.perf_counter() - t0, 2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="ScholarMind - assistant de veille scientifique")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["multi", "single"], default="multi")
    parser.add_argument("--json", action="store_true", help="afficher le résultat complet en JSON")
    args = parser.parse_args()
    result = asyncio.run(run_research(args.question, args.mode))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["answer"])
        print(
            f"\n--- {result['mode']} | {result['model']} | {result['latency_s']} s | "
            f"{len(result['tools_called'])} appels d'outils | {result['revisions']} révision(s)"
        )


if __name__ == "__main__":
    main()
