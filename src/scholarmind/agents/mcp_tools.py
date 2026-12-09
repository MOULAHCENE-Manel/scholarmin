"""Chargement des outils MCP dans LangChain (langchain-mcp-adapters) et utilitaires de parsing."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.types import CallToolResult, TextContent

from scholarmind.config import Settings, get_settings

EMPTY_RESULT_TEXT = "[] (aucun résultat)"


async def ensure_non_empty_result(request, handler):
    """Interceptor MCP : un outil qui renvoie une liste vide produit un message d'outil vide,
    que certains fournisseurs refusent (Groq : erreur 400 « messages.N.content »). On le remplace par un texte."""
    result = await handler(request)
    if isinstance(result, CallToolResult) and not result.content:
        result = result.model_copy(update={"content": [TextContent(type="text", text=EMPTY_RESULT_TEXT)]})
    return result


def build_mcp_client(settings: Settings | None = None) -> MultiServerMCPClient:
    s = settings or get_settings()
    return MultiServerMCPClient(
        {
            "arxiv": {"transport": "streamable_http", "url": s.mcp_arxiv_url},
            "rag": {"transport": "streamable_http", "url": s.mcp_rag_url},
        },
        tool_interceptors=[ensure_non_empty_result],
    )


async def load_mcp_tools(settings: Settings | None = None) -> dict[str, BaseTool]:
    """Découvre dynamiquement les outils exposés par les serveurs MCP -> {nom: outil}."""
    tools = await build_mcp_client(settings).get_tools()
    return {t.name: t for t in tools}


def tool_payload(msg: ToolMessage) -> Any:
    """Extrait la donnée renvoyée par un outil MCP (structured_content, sinon JSON dans le texte)."""
    artifact = getattr(msg, "artifact", None)
    if isinstance(artifact, dict) and artifact.get("structured_content") is not None:
        sc = artifact["structured_content"]
        if isinstance(sc, dict) and set(sc) == {"result"}:
            return sc["result"]
        return sc

    content = msg.content
    texts = (
        [content]
        if isinstance(content, str)
        else [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    )
    parsed = []
    for t in texts:
        try:
            parsed.append(json.loads(t))
        except (json.JSONDecodeError, TypeError):
            parsed.append(t)
    if len(parsed) == 1:
        return parsed[0]
    return parsed


def payloads_for(messages: list[BaseMessage], tool_name: str) -> list[Any]:
    """Toutes les sorties (réussies) d'un outil donné dans une liste de messages."""
    return [
        tool_payload(m) for m in messages if isinstance(m, ToolMessage) and m.name == tool_name and m.status != "error"
    ]


def tool_calls_from(messages: list[BaseMessage], agent: str) -> list[dict]:
    """Journal des appels d'outils (pour le traçage et l'évaluation ToolCorrectness)."""
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                calls.append({"agent": agent, "name": tc["name"], "args": tc.get("args", {})})
    return calls


def text_of(content: Any) -> str:
    """Contenu d'un message -> texte (gère les contenus en blocs, ex. Gemini)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict)))
    return str(content)
