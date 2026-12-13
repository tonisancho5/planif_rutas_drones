PY ?= python3
INSTANCE ?= instances/city_n10.json
ALGO ?= all

.PHONY: install run test instances experiments memoria

install:
	$(PY) -m pip install -r requirements.txt

run:
	$(PY) main.py $(INSTANCE) --algo $(ALGO)

test:
	$(PY) -m unittest -v tests.test_all

instances:
	$(PY) -m experiments.make_instances

experiments:
	$(PY) -m experiments.run

memoria:
	$(PY) docs/memoria.py --nombre "$(NOMBRE)" --fecha "$(FECHA)" --repo "$(REPO)"
