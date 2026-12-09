# ScholarMind

**Assistant multi-agent de veille scientifique basé sur LangGraph, le protocole MCP et des LLM gratuits.**

ScholarMind répond à une question de recherche en cherchant des articles sur arXiv, en lisant leur contenu (RAG),
puis en rédigeant une synthèse dont chaque citation est vérifiée. Le système est entièrement tracé avec LangSmith
et évalué avec DeepEval, en comparaison avec une baseline à agent unique.

## Problématique

> Comment concevoir un système multi-agent fiable, traçable et peu coûteux, reposant sur des LLM gratuits et sur
> le protocole MCP, capable de chercher, d'analyser et de synthétiser de la littérature scientifique, tout en
> mesurant objectivement la qualité de ses réponses et sa robustesse face aux hallucinations de références ?

## Stack technique

| Brique | Technologie |
|---|---|
| Orchestration multi-agent | LangGraph (pattern superviseur), LangChain (`create_agent`) |
| Outils | MCP : deux serveurs FastMCP (`arxiv`, `rag`) chargés via `langchain-mcp-adapters` |
| LLM | Groq (gpt-oss, Llama 3.3), Google Gemini, OpenRouter (modèles `:free`), Ollama (local) |
| RAG | ChromaDB, embeddings locaux all-MiniLM-L6-v2 (ONNX) |
| Évaluation | DeepEval (LLM-as-judge et métriques spécifiques au projet) |
| Observabilité | LangSmith (traces, métadonnées, expériences) |
| Déploiement | Docker, docker-compose, GitHub Actions, GHCR, VM cloud |

## Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> UI[Streamlit :8501] --> API[FastAPI :8000]
    API --> G
    subgraph G[Graphe LangGraph]
        S{Superviseur} --> R[Chercheur]
        S --> A[Analyste]
        S --> W[Synthétiseur]
        S --> C[Critique]
        R & A & W & C --> S
        S --> F[Fin]
    end
    R -- search_papers / get_paper --> M1[(MCP arxiv :8001)]
    A -- ingest_arxiv_paper / query_documents --> M2[(MCP rag :8002)]
    C -- verify_citation --> M1
    M1 --> AX[API arXiv]
    M2 --> CH[(ChromaDB)]
    G -. traces .-> LS[LangSmith]
```

| Agent | Rôle | Outils MCP |
|---|---|---|
| Superviseur | Choisit l'agent suivant (décision LLM encadrée par des garde-fous, repli sur des règles déterministes) | - |
| Chercheur | Recherche les articles pertinents sur arXiv (agent ReAct) | `search_papers`, `get_paper` |
| Analyste | Télécharge et indexe les PDF, puis interroge leur contenu | `ingest_arxiv_paper`, `query_documents` |
| Synthétiseur | Rédige le rapport avec des citations `[arXiv:id]` et le révise à la demande du Critique | - |
| Critique | Vérifie chaque citation (existence, appartenance aux sources) et relit le rapport | `verify_citation` |

Un mode **agent unique**, où un seul agent ReAct dispose de tous les outils, sert de baseline pour l'évaluation.

### Choix de conception

- **MCP plutôt que des outils codés en dur** : les outils sont exposés par des serveurs indépendants et découverts
  dynamiquement. Ils peuvent être réutilisés par n'importe quel client MCP et déployés séparément.
- **Superviseur hybride** : le LLM décide du routage, mais chaque décision est validée par des préconditions
  (pas de rédaction avant l'analyse des articles, pas de fin sans relecture du Critique, nombre d'étapes et de
  révisions borné). En cas de décision invalide
  ou d'erreur du LLM, un routage déterministe prend le relais.
- **Vérification des citations** : le Critique contrôle chaque identifiant cité auprès d'arXiv et vérifie qu'il
  provient bien des sources récupérées. Une citation invalide renvoie le rapport en révision.
- **Fournisseur de LLM interchangeable** : un seul paramètre (`LLM_PROVIDER`) permet de changer de fournisseur.
  Le juge d'évaluation peut utiliser un autre fournisseur que les agents.

### Structure du projet

```
src/scholarmind/
├── config.py               # configuration (variables d'environnement / .env)
├── llm.py                  # fabrique de LLM (Groq, Gemini, OpenRouter, Ollama)
├── mcp_servers/
│   ├── arxiv_server.py     # serveur MCP arXiv : recherche et vérification de citations
│   └── rag_server.py       # serveur MCP RAG : PDF -> chunks -> ChromaDB
├── agents/
│   ├── graph.py            # graphe multi-agent et baseline agent unique
│   ├── prompts.py, state.py, mcp_tools.py
│   └── runner.py           # run_research() et interface en ligne de commande
├── api/main.py             # API FastAPI (/ask, /health)
└── ui/app.py               # interface Streamlit
evaluation/
├── dataset.json            # 12 questions avec réponses et articles de référence
├── judge.py                # adaptateur LLM LangChain -> juge DeepEval
├── metrics.py              # métriques DeepEval et métriques spécifiques
├── run_deepeval.py         # comparaison agent unique / multi-agent
└── langsmith_experiment.py # mêmes métriques sous forme d'expériences LangSmith
tests/                      # tests unitaires et d'intégration du graphe (sans clé API)
deploy/                     # docker-compose de production et guide de déploiement
.github/workflows/          # CI (lint, tests, image Docker) et déploiement
```

## Installation

### Prérequis

- Docker, ou Python 3.12+
- Une clé API gratuite [Groq](https://console.groq.com/keys) et/ou [Gemini](https://aistudio.google.com/apikey)
- Une clé API [LangSmith](https://smith.langchain.com) (facultative, pour le traçage)

```bash
git clone https://github.com/<compte>/scholarmind.git
cd scholarmind
cp .env.example .env    # renseigner les clés API
```

### Avec Docker

```bash
docker compose up --build
```

| Service | Adresse |
|---|---|
| Interface | http://localhost:8501 |
| API (Swagger) | http://localhost:8000/docs |
| État du système et outils MCP découverts | http://localhost:8000/health |

Pour un LLM entièrement local avec Ollama (8 Go de RAM minimum), définir `LLM_PROVIDER=ollama` dans `.env` :

```bash
docker compose --profile ollama up -d
docker compose exec ollama ollama pull qwen2.5:7b
```

### Sans Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

Lancer chaque service dans un terminal séparé :

```bash
make mcp-arxiv   # serveur MCP arXiv (port 8001)
make mcp-rag     # serveur MCP RAG (port 8002)
make api         # API FastAPI (port 8000)
make ui          # interface Streamlit (port 8501)
```

Ou en ligne de commande, une fois les deux serveurs MCP lancés :

```bash
PYTHONPATH=src python -m scholarmind.agents.runner "Comment réduire les hallucinations des systèmes RAG ?" --mode multi
```

### Tests

```bash
make test
```

Les tests n'utilisent aucune clé API : un LLM simulé et des outils factices permettent de vérifier tout le graphe
(routage, boucle de révision, rejet d'une citation inventée, repli du superviseur) ainsi que le parsing des
réponses arXiv et le découpage des documents.

## Observabilité avec LangSmith

Avec `LANGSMITH_TRACING=true` et `LANGSMITH_API_KEY` renseignés, chaque exécution est tracée dans le projet
`LANGSMITH_PROJECT` :

- arbre d'exécution complet : superviseur, agents, appels LLM et appels d'outils MCP ;
- prompts, réponses, nombre de tokens, latence et erreurs à chaque étape ;
- tags `mode:multi|single` et `model:<fournisseur:modèle>` pour filtrer et comparer les exécutions.

Pour un compte hébergé en Europe, utiliser `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`.

## Évaluation avec DeepEval

```bash
make eval        # 5 questions, métriques principales
make eval-full   # dataset complet, toutes les métriques
```

| Métrique | Type | Ce qu'elle mesure |
|---|---|---|
| Citation Validity | spécifique, déterministe | Part des citations `[arXiv:id]` réellement issues des outils (hallucination de références) |
| Reference Recall | spécifique, déterministe | Part des articles de référence attendus qui sont cités |
| Tool Correctness | DeepEval | Utilisation des outils MCP attendus |
| Correctness (G-Eval) | DeepEval, LLM-as-judge | Cohérence avec la réponse de référence |
| Answer Relevancy | DeepEval, LLM-as-judge | Pertinence de la réponse par rapport à la question |
| Faithfulness | DeepEval, LLM-as-judge | Fidélité de la réponse aux passages récupérés |
| Contextual Relevancy | DeepEval, LLM-as-judge | Pertinence des passages récupérés |

Chaque exécution produit dans `evaluation/results/` un rapport Markdown comparant les deux modes (scores, latence,
nombre d'appels d'outils) et un fichier JSON détaillé contenant la justification de chaque score.

DeepEval utilise par défaut un modèle OpenAI payant. `evaluation/judge.py` permet d'utiliser n'importe quel LLM
LangChain comme juge. Le juge est configuré sur un fournisseur différent de celui des agents (`JUDGE_PROVIDER`),
ce qui répartit les quotas et évite qu'un modèle évalue ses propres réponses.

### Expériences LangSmith

```bash
make langsmith
```

Le dataset est envoyé dans LangSmith (`scholarmind-eval`), puis chaque mode est exécuté comme une expérience avec
les mêmes métriques. Les deux expériences peuvent ensuite être comparées côte à côte dans
**Datasets & Experiments**.

### Axes d'expérimentation

| Expérience | Paramètre |
|---|---|
| Agent unique vs multi-agent | `--mode both` |
| Impact de la boucle de critique | `MAX_REVISIONS=0` vs `MAX_REVISIONS=2` |
| Superviseur LLM vs routage déterministe | `SUPERVISOR_MODE=llm` vs `SUPERVISOR_MODE=rules` |
| Comparaison de LLM | `LLM_PROVIDER` / `LLM_MODEL` |

## Intégration et déploiement continus

- **CI** (à chaque push sur `main`) : lint avec Ruff, tests, construction de l'image Docker et publication sur
  `ghcr.io/<compte>/scholarmind`.
- **Deploy** (déclenchement manuel) : déploiement sur une VM cloud via SSH. Voir
  [deploy/gcp/README.md](deploy/gcp/README.md).

## Limites et perspectives

- **Latence** : le mode multi-agent est nettement plus lent que l'agent unique, car il fait plus d'appels LLM et
  d'outils. Paralléliser l'ingestion des articles et utiliser un modèle plus léger pour certains agents
  permettrait de la réduire.
- **Quotas des API gratuites** : les limites de tokens par jour restreignent la taille des évaluations. Un
  mécanisme de repli automatique vers un autre modèle est envisagé.
- **Recherche arXiv** : l'API arXiv repose sur des mots-clés, ce qui peut remonter des articles peu pertinents.
  Une recherche sémantique ou un reranking améliorerait la sélection.
- **Taille du dataset** : 12 questions permettent de comparer les approches, mais pas de conclure de façon
  statistiquement robuste.

## Dépannage

| Problème | Solution |
|---|---|
| `429 Too Many Requests` | Quota de l'API gratuite atteint : réduire `--limit`, augmenter `--pause` ou changer de modèle |
| Modèle introuvable | Les noms de modèles gratuits évoluent : définir `LLM_MODEL` ou `JUDGE_MODEL` dans `.env` |
| `/health` renvoie `degraded` | Les serveurs MCP ne sont pas joignables : vérifier `MCP_ARXIV_URL` et `MCP_RAG_URL` |
| Le modèle Ollama n'appelle pas les outils | Utiliser un modèle compatible avec le *tool calling* (`qwen2.5:7b`, `llama3.1:8b`) |
| Recherche arXiv lente | L'API arXiv impose une requête toutes les 3 secondes (limitation intégrée au serveur MCP) |
