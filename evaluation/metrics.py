"""Métriques DeepEval : métriques LLM-as-judge + métriques déterministes maison."""

from __future__ import annotations

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    ToolCorrectnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

from scholarmind.agents.graph import extract_citations


class CitationValidityMetric(BaseMetric):
    """Anti-hallucination : part des citations [arXiv:id] de la réponse qui proviennent réellement des
    articles renvoyés par les outils MCP. 0 si aucune citation."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        cited = extract_citations(test_case.actual_output or "")
        retrieved = set((test_case.metadata or {}).get("retrieved_ids", []))
        if not cited:
            self.score, self.reason = 0.0, "aucune citation dans la réponse"
        else:
            bad = [c for c in cited if c not in retrieved]
            self.score = round(1 - len(bad) / len(cited), 3)
            self.reason = f"{len(cited) - len(bad)}/{len(cited)} citations valides" + (
                f" ; inventées/hors sources : {bad}" if bad else ""
            )
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Citation Validity"


class ReferenceRecallMetric(BaseMetric):
    """Part des articles de référence attendus (dataset) qui sont cités dans la réponse."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        expected = (test_case.metadata or {}).get("expected_ids", [])
        cited = set(extract_citations(test_case.actual_output or ""))
        if not expected:
            self.score, self.reason = 1.0, "pas de référence attendue"
        else:
            found = [e for e in expected if e in cited]
            self.score = round(len(found) / len(expected), 3)
            self.reason = f"{len(found)}/{len(expected)} références attendues citées ({expected})"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Reference Recall"


def build_metrics(judge: DeepEvalBaseLLM, profile: str = "full") -> list[BaseMetric]:
    """profile="fast" : peu d'appels au juge (adapté aux quotas gratuits) ; "full" : toutes les métriques."""
    correctness = GEval(
        name="Correctness",
        criteria=(
            "Évalue si la réponse (actual output) est factuellement cohérente avec la réponse de référence "
            "(expected output) et répond bien à la question (input). Des détails supplémentaires corrects ne "
            "sont pas pénalisés ; les contradictions et les omissions des points clés le sont."
        ),
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model=judge,
        threshold=0.5,
    )
    metrics: list[BaseMetric] = [
        CitationValidityMetric(),
        ReferenceRecallMetric(),
        ToolCorrectnessMetric(model=judge, threshold=0.5),
        correctness,
        AnswerRelevancyMetric(model=judge, threshold=0.6),
    ]
    if profile == "full":
        metrics += [
            FaithfulnessMetric(model=judge, threshold=0.6),
            ContextualRelevancyMetric(model=judge, threshold=0.4),
        ]
    return metrics
