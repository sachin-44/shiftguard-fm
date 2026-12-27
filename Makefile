# Common tasks. Run `pip install -r requirements.txt && pip install -e .` first.
.PHONY: repro test lint serve console docker gate mlflow bench verify lifecycle

repro:            ## run the full DVC pipeline (download -> features -> experiments -> registry -> monitoring)
	dvc repro

test:
	pytest -q

lint:
	ruff check src app tests scripts && ruff format --check src app tests scripts

gate:             ## the CI release gate on the golden set
	python -m shiftguard.release_gate --model models/champion.joblib --golden tests/fixtures/golden.npz

serve:
	uvicorn shiftguard.api:app --port 8000

console:
	API_URL=http://localhost:8000 streamlit run app/streamlit_app.py

docker:
	docker compose up --build

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlruns.db

bench:            ## CPU latency per image (handcrafted, head, DINOv2-S), then refresh the results tables
	python -m shiftguard.benchmark && python -m shiftguard.report

verify:           ## recompute every pre-registered analysis and check every paper/report number against it
	bash scripts/verify_all.sh

lifecycle:        ## one-command lifecycle demo: monitor, decide, validate, deploy, roll back, with a hash-chained audit log
	PYTHONPATH=src python -m shiftguard.lifecycle && PYTHONPATH=src python -m shiftguard.lifecycle verify
	PYTHONPATH=src python -m shiftguard.lifecycle --gate update_check && PYTHONPATH=src python -m shiftguard.lifecycle verify --gate update_check
