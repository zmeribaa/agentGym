# agentgym — one-command demos. Run `make help` for the list.

.PHONY: help setup rust image test qa bench determinism demo-fast demo-terminal api dashboard

help:
	@echo "make setup        install Python deps"
	@echo "make rust         build + install the Rust core (needs Rust toolchain)"
	@echo "make image        build the sandbox Docker image"
	@echo "make test         run the test suite"
	@echo "make qa           run the task QA pipeline (deep)"
	@echo "make bench        run the throughput benchmark (steps/sec)"
	@echo "make determinism  prove byte-identical seeded rollouts"
	@echo "make demo-fast    run the fast grid env with the oracle policy"
	@echo "make demo-terminal run a terminal task with Claude (needs ANTHROPIC_API_KEY)"
	@echo "make api          start the FastAPI backend on :8000"
	@echo "make dashboard    start the React dashboard on :5173"

setup:
	pip install -r requirements.txt

rust:
	cd rust_core && maturin build --release && \
	pip install --force-reinstall --no-deps target/wheels/agentgym_rust-*.whl

image:
	docker build -t agent-gym:latest -f Dockerfile .

test:
	python -m pytest tests/ -q

qa:
	python -m agentgym.tasks.qa --deep

bench:
	python benchmarks/bench_throughput.py

determinism:
	python tests/test_determinism.py

demo-fast:
	python run_agent.py grid_nav --seed 7

demo-terminal:
	python run_agent.py hello_world

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	cd dashboard && npm install && npm run dev
