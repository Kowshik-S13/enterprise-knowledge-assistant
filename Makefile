.PHONY: install lint format typecheck test cov check serve ui chat eval docker-up docker-down

install:        ## Install with dev + UI + dense-retrieval extras
	uv sync --extra dev --extra ui --extra dense

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

cov:
	uv run pytest --cov=atlas --cov-report=term-missing

check: lint typecheck test   ## Everything CI runs

serve:          ## API on http://127.0.0.1:8000 (docs at /docs)
	uv run atlas serve --reload

ui:             ## Streamlit demo UI on http://localhost:8501
	uv run streamlit run ui/streamlit_app.py

chat:           ## Terminal chat
	uv run atlas chat

eval:           ## Run the eval suite against the real model (free-tier quota or credits)
	uv run python -m evals.run_evals --judge

docker-up:
	docker compose up --build

docker-down:
	docker compose down
