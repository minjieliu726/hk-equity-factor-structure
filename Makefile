.PHONY: install results test

install:
	python -m pip install -r requirements.txt

results:
	python scripts/run_all.py

test:
	python -m pytest -q
