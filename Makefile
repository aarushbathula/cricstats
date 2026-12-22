# Steps, in order. Each writes tables in results/v2/ and needs the raw data (README, "Data"), except figures and test.
# results/ (without v2) holds the superseded pre-audit tables and is never overwritten.
PY    ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUN    = PYTHONPATH=src $(PY) -m t20skill
STEPS  = ingest descriptives repeatability forecast shrinkage runvalue stabilisation marcel repeat_fair wicketfc persistence calibration intent dependence dismissal toss wides figures
FORWARD = freeze settle   # the 2027 forward test (docs/forward-test-2027.md); not part of `all`

.PHONY: all venv test $(STEPS) $(FORWARD)
all: $(STEPS)

venv:
	uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
$(STEPS) $(FORWARD):
	$(RUN) $@
test:            # no data needed: runs on a synthetic world (about 7 minutes; the leakage checks refit models with the cache off)
	$(PY) -m pytest -q
