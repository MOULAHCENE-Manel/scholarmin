"""Expériences LangSmith : le dataset est envoyé dans LangSmith, chaque mode (single / multi) devient
une « Experiment » comparable côte à côte dans l'interface LangSmith (onglet Datasets & Experiments).
Les évaluateurs réutilisent les métriques DeepEval.

    python -m evaluation.langsmith_experiment --mode both --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv

load_dotenv()

from deepeval.test_case import LLMTestCase, ToolCall  # noqa: E402
from langsmith import Client, aevaluate  # noqa: E402

from evaluation.judge import get_judge  # noqa: E402
from evaluation.metrics import CitationValidityMetric, ReferenceRecallMetric, build_metrics  # noqa: E402
from evaluation.run_deepeval import EXPECTED_TOOLS, load_dataset  # noqa: E402
from scholarmind.agents.mcp_tools import load_mcp_tools  # noqa: E402
from scholarmind.agents.runner import run_research  # noqa: E402
from scholarmind.config import get_settings  # noqa: E402
from scholarmind.llm import get_llm, model_label  # noqa: E402

DATASET_NAME = "scholarmind-eval"
LLM_METRICS = {
    "correctness": "Correctness [GEval]",
    "answer_relevancy": "Answer Relevancy",
    "faithfulness": "Faithfulness",
}


def sync_dataset(client: Client, limit: int | None) -> str:
    """Crée (ou complète) le dataset LangSmith à partir de evaluation/dataset.json."""
    examples = load_dataset(limit)
    if client.has_dataset(dataset_name=DATASET_NAME):
        ds = client.read_dataset(dataset_name=DATASET_NAME)
        existing = {e.metadata.get("id") for e in client.list_examples(dataset_id=ds.id) if e.metadata}
    else:
        ds = client.create_dataset(DATASET_NAME, description="Questions de veille scientifique ScholarMind")
        existing = set()
    new = [
        {
            "inputs": {"question": ex["question"]},
            "outputs": {"expected_output": ex["expected_output"], "expected_arxiv_ids": ex["expected_arxiv_ids"]},
            "metadata": {"id": ex["id"]},
        }
        for ex in examples
        if ex["id"] not in existing
    ]
    if new:
        client.create_examples(dataset_id=ds.id, examples=new)
    print(f"Dataset LangSmith '{DATASET_NAME}' : {len(existing) + len(new)} exemples ({len(new)} ajoutés)")
    return DATASET_NAME


def make_evaluators(profile: str):
    judge = get_judge()

    def case(inputs: dict, outputs: dict, reference_outputs: dict) -> LLMTestCase:
        return LLMTestCase(
            input=inputs["question"],
            actual_output=outputs.get("answer") or "(vide)",
            expected_output=reference_outputs["expected_output"],
            retrieval_context=[c[:1500] for c in outputs.get("retrieval_context", [])[:8]] or ["(aucun)"],
            tools_called=[ToolCall(name=n) for n in dict.fromkeys(t["name"] for t in outputs.get("tools_called", []))],
            expected_tools=[ToolCall(name=n) for n in EXPECTED_TOOLS],
            metadata={
                "expected_ids": reference_outputs.get("expected_arxiv_ids", []),
                "retrieved_ids": [p["arxiv_id"] for p in outputs.get("papers", [])],
            },
        )

    def wrap(metric_factory, key: str):
        async def evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
            metric = metric_factory()
            try:
                await metric.a_measure(case(inputs, outputs, reference_outputs))
            except Exception as exc:  # noqa: BLE001
                return {"key": key, "score": None, "comment": f"erreur : {exc}"}
            return {"key": key, "score": metric.score, "comment": metric.reason}

        evaluator.__name__ = key
        return evaluator

    evaluators = [
        wrap(CitationValidityMetric, "citation_validity"),
        wrap(ReferenceRecallMetric, "reference_recall"),
    ]
    if profile != "deterministic":
        keys = ["correctness", "answer_relevancy"] + (["faithfulness"] if profile == "full" else [])
        for key in keys:
            evaluators.append(wrap(lambda key=key: _fresh_metric(judge, LLM_METRICS[key]), key))

    async def tool_calls(inputs, outputs, reference_outputs) -> dict:
        return {"key": "n_tool_calls", "score": len(outputs.get("tools_called", []))}

    async def latency(inputs, outputs, reference_outputs) -> dict:
        return {"key": "latency_s", "score": outputs.get("latency_s")}

    return evaluators + [tool_calls, latency]


def _fresh_metric(judge, name: str):
    """Nouvelle instance de métrique à chaque appel (les métriques DeepEval stockent leur état)."""
    return next(m for m in build_metrics(judge, "full") if m.__name__ == name)


async def run(mode: str, dataset: str, profile: str, concurrency: int) -> None:
    s = get_settings()
    llm, tools = get_llm(settings=s), await load_mcp_tools(s)

    async def target(inputs: dict) -> dict:
        r = await run_research(inputs["question"], mode, settings=s, llm=llm, tools=tools)
        r.pop("trace", None)
        return r

    results = await aevaluate(
        target,
        data=dataset,
        evaluators=make_evaluators(profile),
        experiment_prefix=f"{mode}-{model_label(s).replace(':', '-').replace('/', '-')}",
        metadata={"mode": mode, "model": model_label(s), "supervisor_mode": s.supervisor_mode},
        max_concurrency=concurrency,
    )
    print(f"Expérience terminée : {results.experiment_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multi", "single", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--profile", choices=["deterministic", "fast", "full"], default="fast")
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()

    dataset = sync_dataset(Client(), args.limit)
    for mode in ["single", "multi"] if args.mode == "both" else [args.mode]:
        asyncio.run(run(mode, dataset, args.profile, args.concurrency))
    print(json.dumps({"voir": "https://smith.langchain.com -> Datasets & Experiments -> " + DATASET_NAME}))


if __name__ == "__main__":
    main()
