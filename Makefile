# Makefile para ejecución reproducible con un único comando
# Autor: Jose Javier Guerrero

PYTHON := python3

.PHONY: run test clean

run:
	$(PYTHON) main.py

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -rf results __pycache__ common/__pycache__ exact_bb/__pycache__ geo_heuristic/__pycache__ metaheuristic/__pycache__ tests/__pycache__
