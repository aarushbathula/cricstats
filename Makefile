# Steps, in order. Each writes tables in results/v2/ and needs the raw data (README, "Data"), except figures and test.
# results/ (without v2) holds the superseded pre-audit tables and is never overwritten.
PY    ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUN    = PYTHONPATH=src $(PY) -m t20skill
STEPS  = ingest descriptives repeatability forecast shrinkage runvalue stabilisation marcel repeat_fair wicketfc persistence calibration intent dependence dismissal toss figures

.PHONY: all venv test $(STEPS)
all: $(STEPS)

venv:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
$(STEPS):
	$(RUN) $@
test:            # no data needed: runs on a synthetic world (about 7 minutes; the leakage checks refit models with the cache off)
	$(PY) -m pytest -q
