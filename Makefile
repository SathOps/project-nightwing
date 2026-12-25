.PHONY: setup run test test-fast eval bench dashboard videos report

setup:            ## create the venv and install everything
	python3.12 -m venv .venv && . .venv/bin/activate && pip install -e ".[all]"

run:              ## simulate and process the 24 h scenario
	nightwing run --jsonl results/run_log.jsonl

test:             ## full test suite (includes slow + live-model tests)
	pytest

test-fast:        ## unit + integration only
	pytest -m "not slow and not models"

eval:             ## ground-truth evaluation over 10 noise seeds
	nightwing evaluate --seeds 10 --out results/eval_default.json

bench:            ## scalability benchmark
	nightwing bench --frames 10000,50000,200000

dashboard:        ## Streamlit dashboard
	nightwing dashboard

videos:           ## download the CC-licensed sample drone clips
	bash scripts/fetch_sample_videos.sh

report:           ## rebuild figures and the PDF report
	python report/make_figures.py && python report/build_pdf.py
