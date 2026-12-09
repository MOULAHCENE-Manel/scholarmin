"""Configuration centralisée (lue depuis les variables d'environnement / .env)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Charge le .env dans os.environ (nécessaire pour LANGSMITH_* lu directement par LangChain).
load_dotenv()

Provider = Literal["groq", "gemini", "openrouter", "ollama"]

# Modèles par défaut (gratuits) pour chaque fournisseur. Les noms de modèles
# évoluent souvent : surchargez-les avec LLM_MODEL / JUDGE_MODEL dans le .env.
DEFAULT_MODELS: dict[str, str] = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-3.5-flash-lite",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "ollama": "qwen2.5:7b",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM des agents ---
    llm_provider: Provider = "groq"
    llm_model: str | None = None
    llm_temperature: float = 0.1

    # --- LLM juge (évaluations DeepEval) ---
    judge_provider: Provider | None = None  # par défaut : même fournisseur que les agents
    judge_model: str | None = None

    # --- Clés API (toutes ont un niveau gratuit) ---
    groq_api_key: str | None = None
    google_api_key: str | None = None
    openrouter_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # --- Serveurs MCP ---
    mcp_arxiv_url: str = "http://localhost:8001/mcp"
    mcp_rag_url: str = "http://localhost:8002/mcp"

    # --- Stockage RAG ---
    chroma_dir: str = "./data/chroma"

    # --- Comportement du graphe ---
    supervisor_mode: Literal["llm", "rules"] = "llm"
    max_revisions: int = 2
    max_supervisor_steps: int = 12
    max_papers: int = 4

    # --- API / UI ---
    api_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
