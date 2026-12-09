PY ?= python
export PYTHONPATH := src

.PHONY: install data benchmark report app test lint smoke clean

install:
	$(PY) -m pip install -e ".[app,dev]"

data:  ## download Online Retail II (about 45 MB zip, checksum-verified); first load converts the xlsx (~2 min)
	$(PY) -c "from customer_lab.data import download_retail, load_transactions; download_retail('data/raw'); load_transactions('data/raw')"

benchmark:  ## three experiments; about 10 minutes on a laptop CPU, resumable
	$(PY) scripts/run_benchmark.py

report:  ## tables, figures and the README results block
	$(PY) scripts/make_report.py

app:
	$(PY) -m customer_lab.app

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:  ## whole pipeline on invented toy tables: no download
	$(PY) scripts/smoke.py

clean:
	rm -rf results/smoke .pytest_cache .ruff_cache
