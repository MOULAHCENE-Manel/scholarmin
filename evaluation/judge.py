"""Adaptateur : n'importe quel LLM LangChain gratuit (Groq, Gemini, OpenRouter, Ollama) comme juge DeepEval.

Par défaut, DeepEval utilise un modèle OpenAI (payant) : on lui passe ce juge pour rester gratuit.
"""

from __future__ import annotations

import json

from deepeval.models import DeepEvalBaseLLM
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from scholarmind.agents.mcp_tools import text_of
from scholarmind.config import DEFAULT_MODELS, get_settings
from scholarmind.llm import get_judge_llm


class LangChainJudge(DeepEvalBaseLLM):
    def __init__(self, llm: BaseChatModel, name: str):
        self.llm = llm
        self._name = name
        super().__init__(model=name)

    def load_model(self, *args, **kwargs):
        return self.llm

    def get_model_name(self, *args, **kwargs) -> str:
        return self._name

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **kwargs):
        return self._coerce(text_of(self.llm.invoke(prompt).content), schema)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **kwargs):
        resp = await self.llm.ainvoke(prompt)
        return self._coerce(text_of(resp.content), schema)

    @staticmethod
    def _coerce(text: str, schema: type[BaseModel] | None):
        """Si DeepEval fournit un schéma, on essaie de valider le JSON ; sinon on renvoie le texte brut
        (DeepEval le parsera lui-même)."""
        if schema is None:
            return text
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            candidate = candidate[candidate.find("\n") + 1 :] if "\n" in candidate else candidate
        start = min((i for i in (candidate.find("{"), candidate.find("[")) if i != -1), default=-1)
        if start != -1:
            end = max(candidate.rfind("}"), candidate.rfind("]"))
            try:
                return schema.model_validate(json.loads(candidate[start : end + 1]))
            except Exception:  # noqa: BLE001
                pass
        return text


def get_judge() -> LangChainJudge:
    s = get_settings()
    provider = s.judge_provider or s.llm_provider
    model = s.judge_model or (s.llm_model if provider == s.llm_provider else None) or DEFAULT_MODELS[provider]
    return LangChainJudge(get_judge_llm(s), f"{provider}:{model}")
