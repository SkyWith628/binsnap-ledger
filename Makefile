.PHONY: run test eval figures report docker
run:        ## start the app on http://127.0.0.1:8000
	uvicorn binsnap.app:create_app --factory
test:
	python -m pytest -q tests
eval:       ## download Nutrition5k overhead photos (1.4 GB), retrain the head, recompute every number
	pip install -r requirements.txt
	python -m eval.featurize --shift
	python -m eval.run_eval
	python -m eval.make_samples
	python -m eval.make_figures
	python -m eval.make_report
docker:
	docker build -t binsnap-ledger . && docker run --rm -p 8000:8000 binsnap-ledger
