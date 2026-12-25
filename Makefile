.PHONY: help setup run test test-fast lint eval bench serve dashboard docker videos report

help:             ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## */\t/' | expand -t 14

setup:            ## create the venv and install everything
	python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[all]"

run:              ## simulate and process the 24 h scenario
	nightwing run

test:             ## full test suite, including live-model tests
	pytest

test-fast:        ## no slow tests, no model weights
	pytest -m "not slow and not models"

lint:             ## lint and check accuracy floors
	ruff check . && python scripts/check_quality.py

eval:             ## ground-truth evaluation over 10 noise seeds
	nightwing evaluate --seeds 10 --out results/eval_default.json

bench:            ## scalability benchmark
	nightwing bench --frames 10000,50000,200000

serve:            ## live HTTP service at http://127.0.0.1:8000
	nightwing serve

dashboard:        ## Streamlit dashboard at http://localhost:8501
	nightwing dashboard

docker:           ## service + dashboard in containers (needs NIGHTWING_API_KEY in .env)
	docker compose up --build -d

videos:           ## download the CC-licensed sample drone clips
	bash scripts/fetch_sample_videos.sh

report:           ## rebuild figures and the PDF report
	python report/make_figures.py && python report/build_pdf.py
