PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup fetch run test reproduce forward
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

fetch:   ## download + cache game logs (skips cached seasons)
	$(PY) -m fantasy_quant fetch

run:     ## features -> walk-forward backtest -> results/ + README results block
	$(PY) -m fantasy_quant run

test:
	$(PY) -m pytest -q

reproduce: test fetch run   ## the one command: tests, data, backtest, report

forward: ## refresh live season, log projections for the next days, score finished games
	$(PY) -m fantasy_quant refresh
	$(PY) -m fantasy_quant project
	$(PY) -m fantasy_quant score
