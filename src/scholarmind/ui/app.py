"""Interface Streamlit. Lancement : streamlit run src/scholarmind/ui/app.py"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="ScholarMind", page_icon="📚", layout="wide")
st.title("📚 ScholarMind")
st.caption("Assistant multi-agent de veille scientifique : LangGraph, MCP, LLM gratuits, LangSmith")

with st.sidebar:
    st.header("Paramètres")
    mode = st.radio(
        "Architecture",
        ["multi", "single"],
        format_func=lambda m: "Multi-agent (superviseur)" if m == "multi" else "Agent unique (baseline)",
    )
    try:
        health = httpx.get(f"{API_URL}/health", timeout=10).json()
        st.success(f"API : {health['status']} · {health['model']}")
        st.caption("Outils MCP : " + ", ".join(health["mcp_tools"]))
    except Exception as exc:  # noqa: BLE001
        st.error(f"API injoignable ({API_URL}) : {exc}")

question = st.text_area(
    "Votre question de recherche",
    placeholder="Ex. : Quelles sont les principales approches pour réduire les hallucinations dans les systèmes RAG ?",
    height=100,
)

if st.button("Lancer la recherche", type="primary", disabled=len(question.strip()) < 5):
    with st.spinner("Les agents travaillent (recherche, lecture des PDF, rédaction, vérification)…"):
        try:
            resp = httpx.post(f"{API_URL}/ask", json={"question": question, "mode": mode}, timeout=600)
            resp.raise_for_status()
            r = resp.json()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur : {exc}")
            st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latence", f"{r['latency_s']} s")
    c2.metric("Appels d'outils", len(r["tools_called"]))
    c3.metric("Articles", len(r["papers"]))
    c4.metric("Révisions", r["revisions"])

    tab_answer, tab_papers, tab_trace = st.tabs(["Réponse", "Articles", "Trace des agents"])
    with tab_answer:
        st.markdown(r["answer"])
        if r.get("critique"):
            ok = r["critique"]["approved"]
            (st.success if ok else st.warning)(
                "Validé par le critique" if ok else f"Non validé : {r['critique']['feedback']}"
            )
    with tab_papers:
        for p in r["papers"]:
            st.markdown(f"**[{p['title']}]({p.get('abs_url', '')})** ({p.get('published', '')}), arXiv:{p['arxiv_id']}")
            st.caption(p.get("summary", "")[:400])
    with tab_trace:
        st.json({"trace": r["trace"], "tools_called": r["tools_called"]}, expanded=False)
    st.caption("La trace complète (prompts, appels MCP, tokens) est visible dans LangSmith.")
