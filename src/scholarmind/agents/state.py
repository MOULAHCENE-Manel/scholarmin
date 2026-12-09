"""État partagé du graphe multi-agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

AgentName = Literal["researcher", "analyst", "writer", "critic", "FINISH"]


class ResearchState(TypedDict, total=False):
    question: str
    papers: list[dict]  # articles trouvés par le Chercheur
    notes: str  # analyse produite par l'Analyste
    retrieval_context: list[str]  # passages RAG (pour Faithfulness)
    draft: str  # rapport du Synthétiseur
    critique: dict | None  # {"approved": bool, "feedback": str, "citations": [...]}
    revision_count: int
    steps: int
    next_agent: AgentName
    route_reason: str
    final_answer: str
    # journaux cumulés (reducer = concaténation)
    tools_called: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
