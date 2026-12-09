"""Évaluation du système avec DeepEval : agent unique vs multi-agent.

Exemples :
    python -m evaluation.run_deepeval --mode both --limit 5 --profile fast
    python -m evaluation.run_deepeval --mode multi --profile full

Les exécutions des agents sont tracées dans LangSmith (si LANGSMITH_TRACING=true) ;
les scores et un rapport comparatif sont écrits dans evaluation/results/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime
from pathlib import Path

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.test_case import LLMTestCase, ToolCall
from dotenv import load_dotenv

load_dotenv()

from evaluation.judge import get_judge  # noqa: E402
from evaluation.metrics import build_metrics  # noqa: E402
from scholarmind.agents.graph import extract_citations  # noqa: E402
from scholarmind.agents.mcp_tools import load_mcp_tools  # noqa: E402
from scholarmind.agents.runner import run_research  # noqa: E402
from scholarmind.config import get_settings  # noqa: E402
from scholarmind.llm import get_llm, model_label  # noqa: E402

HERE = Path(__file__).parent
EXPECTED_TOOLS = ["search_papers", "ingest_arxiv_paper", "query_documents"]


def load_dataset(limit: int | None = None) -> list[dict]:
    data = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    return data[:limit] if limit else data


def to_test_case(example: dict, result: dict) -> LLMTestCase:
    called = list(dict.fromkeys(t["name"] for t in result["tools_called"]))
    return LLMTestCase(
        name=f"{result['mode']}-{example['id']}",
        input=example["question"],
        actual_output=result["answer"] or "(vide)",
        expected_output=example["expected_output"],
        # on limite la taille du contexte pour rester sous les quotas de tokens des LLM gratuits
        retrieval_context=[c[:1500] for c in result["retrieval_context"][:8]] or ["(aucun contexte)"],
        tools_called=[ToolCall(name=n) for n in called],
        expected_tools=[ToolCall(name=n) for n in EXPECTED_TOOLS],
        completion_time=result["latency_s"],
        metadata={
            "expected_ids": example.get("expected_arxiv_ids", []),
            "retrieved_ids": [p["arxiv_id"] for p in result["papers"]],
            "cited_ids": extract_citations(result["answer"]),
            "n_tool_calls": len(result["tools_called"]),
            "revisions": result["revisions"],
        },
    )


async def collect(mode: str, dataset: list[dict], pause: float) -> tuple[list[LLMTestCase], list[dict]]:
    s = get_settings()
    llm, tools = get_llm(settings=s), await load_mcp_tools(s)
    cases, runs = [], []
    for i, ex in enumerate(dataset, 1):
        print(f"[{mode}] {i}/{len(dataset)} {ex['id']} : {ex['question'][:70]}…", flush=True)
        try:
            r = await run_research(ex["question"], mode, settings=s, llm=llm, tools=tools)
        except Exception as exc:  # noqa: BLE001
            print(f"   ✗ échec : {type(exc).__name__}: {exc}")
            r = {
                "mode": mode,
                "answer": "",
                "papers": [],
                "retrieval_context": [],
                "tools_called": [],
                "latency_s": 0.0,
                "revisions": 0,
                "error": str(exc),
            }
        runs.append({"id": ex["id"], **{k: v for k, v in r.items() if k != "trace"}})
        cases.append(to_test_case(ex, r))
        await asyncio.sleep(pause)  # ménage les quotas des API gratuites
    return cases, runs


def summarize(mode: str, eval_result, cases: list[LLMTestCase]) -> dict:
    per_metric: dict[str, list[float]] = {}
    passed = 0
    for tr in eval_result.test_results:
        passed += bool(tr.success)
        for md in tr.metrics_data or []:
            if md.score is not None:
                per_metric.setdefault(md.name, []).append(md.score)
    return {
        "mode": mode,
        "n": len(cases),
        "pass_rate": round(passed / max(len(cases), 1), 3),
        "metrics": {k: round(statistics.mean(v), 3) for k, v in per_metric.items()},
        "avg_latency_s": round(statistics.mean(c.completion_time or 0 for c in cases), 2),
        "avg_tool_calls": round(statistics.mean(c.metadata["n_tool_calls"] for c in cases), 2),
    }


def markdown_report(summaries: list[dict], model: str, judge: str) -> str:
    metric_names = sorted({m for s in summaries for m in s["metrics"]})
    head = "| Métrique | " + " | ".join(s["mode"] for s in summaries) + " |"
    sep = "|---|" + "---|" * len(summaries)
    rows = [f"| {m} | " + " | ".join(str(s["metrics"].get(m, "-")) for s in summaries) + " |" for m in metric_names]
    rows += [
        "| **Taux de réussite (tous critères)** | " + " | ".join(str(s["pass_rate"]) for s in summaries) + " |",
        "| Latence moyenne (s) | " + " | ".join(str(s["avg_latency_s"]) for s in summaries) + " |",
        "| Appels d'outils moyens | " + " | ".join(str(s["avg_tool_calls"]) for s in summaries) + " |",
    ]
    return (
        f"# Rapport d'évaluation ScholarMind\n\n- Date : {datetime.now():%Y-%m-%d %H:%M}\n"
        f"- Modèle des agents : `{model}`\n- Juge DeepEval : `{judge}`\n- Questions : {summaries[0]['n']}\n\n"
        + "\n".join([head, sep, *rows])
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multi", "single", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="nombre de questions (par défaut : toutes)")
    ap.add_argument("--profile", choices=["fast", "full"], default="fast")
    ap.add_argument("--pause", type=float, default=5.0, help="pause (s) entre deux questions")
    ap.add_argument("--concurrency", type=int, default=1, help="appels simultanés au juge")
    args = ap.parse_args()

    dataset = load_dataset(args.limit)
    judge = get_judge()
    modes = ["single", "multi"] if args.mode == "both" else [args.mode]
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summaries = []

    for mode in modes:
        cases, runs = asyncio.run(collect(mode, dataset, args.pause))
        print(f"\n== Évaluation DeepEval ({mode}, juge {judge.get_model_name()}) ==")
        result = evaluate(
            test_cases=cases,
            metrics=build_metrics(judge, args.profile),
            async_config=AsyncConfig(run_async=True, max_concurrent=args.concurrency, throttle_value=1),
            display_config=DisplayConfig(print_results=False, show_indicator=True),
            error_config=ErrorConfig(ignore_errors=True),
        )
        summary = summarize(mode, result, cases)
        summaries.append(summary)
        details = [
            {
                "name": tr.name,
                "success": tr.success,
                "metrics": [
                    {"name": m.name, "score": m.score, "success": m.success, "reason": m.reason, "error": m.error}
                    for m in (tr.metrics_data or [])
                ],
            }
            for tr in result.test_results
        ]
        (out_dir / f"{stamp}_{mode}.json").write_text(
            json.dumps({"summary": summary, "details": details, "runs": runs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report = markdown_report(summaries, model_label(), judge.get_model_name())
    (out_dir / f"{stamp}_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Résultats détaillés : {out_dir}/{stamp}_*.json")


if __name__ == "__main__":
    main()
