.PHONY: install mcp-arxiv mcp-rag api ui test lint up down eval eval-full langsmith

install:
	pip install -r requirements-dev.txt

mcp-arxiv:
	PYTHONPATH=src python -m scholarmind.mcp_servers.arxiv_server

mcp-rag:
	PYTHONPATH=src python -m scholarmind.mcp_servers.rag_server

api:
	PYTHONPATH=src uvicorn scholarmind.api.main:app --reload --port 8000

ui:
	streamlit run src/scholarmind/ui/app.py

test:
	pytest -q

lint:
	ruff check src evaluation tests

up:
	docker compose up --build -d

down:
	docker compose down

eval:
	PYTHONPATH=src:. python -m evaluation.run_deepeval --mode both --limit 5 --profile fast

eval-full:
	PYTHONPATH=src:. python -m evaluation.run_deepeval --mode both --profile full

langsmith:
	PYTHONPATH=src:. python -m evaluation.langsmith_experiment --mode both --limit 5
