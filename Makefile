ifeq ($(OS),Windows_NT)
	PYTHON ?= python
else
	PYTHON ?= python3
endif

.PHONY: all run generate test benchmark clean

all: run

run: generate test benchmark

generate:
	$(PYTHON) generate_instances.py

test:
	$(PYTHON) -m unittest -v test_routing.py

benchmark:
	$(PYTHON) benchmark.py

clean:
	rm -rf __pycache__ common/__pycache__ exact_bb/__pycache__ geo_heuristic/__pycache__ metaheuristic/__pycache__ instances results