"""Fabrique de LLM gratuits : Groq, Google Gemini, OpenRouter (modèles :free) ou Ollama (local)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from scholarmind.config import DEFAULT_MODELS, Settings, get_settings


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    s = settings or get_settings()
    provider = provider or s.llm_provider
    model = model or (s.llm_model if provider == s.llm_provider else None) or DEFAULT_MODELS[provider]
    temperature = s.llm_temperature if temperature is None else temperature

    if provider == "groq":
        from langchain_groq import ChatGroq

        _require(s.groq_api_key, "GROQ_API_KEY")
        return ChatGroq(model=model, temperature=temperature, api_key=s.groq_api_key, max_retries=3)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        _require(s.google_api_key, "GOOGLE_API_KEY")
        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, google_api_key=s.google_api_key, max_retries=3
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        _require(s.openrouter_api_key, "OPENROUTER_API_KEY")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=s.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            max_retries=3,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=temperature, base_url=s.ollama_base_url)

    raise ValueError(f"Fournisseur LLM inconnu : {provider}")


def get_judge_llm(settings: Settings | None = None) -> BaseChatModel:
    """LLM utilisé comme juge pour les évaluations (température 0)."""
    s = settings or get_settings()
    provider = s.judge_provider or s.llm_provider
    model = s.judge_model or (s.llm_model if provider == s.llm_provider else None)
    return get_llm(provider=provider, model=model, temperature=0.0, settings=s)


def model_label(settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return f"{s.llm_provider}:{s.llm_model or DEFAULT_MODELS[s.llm_provider]}"


def _require(value: str | None, name: str) -> None:
    if not value:
        raise RuntimeError(f"La variable d'environnement {name} est manquante (voir .env.example).")
