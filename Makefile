PYTHON ?= /home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python
CPP_BUILD_DIR ?= cpp/build

.PHONY: help build-cpp test-cpp test-py test bench-cpp bench-regression clean

help:
	@echo "Available targets:"
	@echo "  make build-cpp        Configure & compile C++17 core library, parity test, and benchmark"
	@echo "  make test-cpp         Run C++17 golden vector parity tests via ctest"
	@echo "  make test-py          Run full Python pytest suite (tests/)"
	@echo "  make test             Run BOTH C++17 and Python test suites"
	@echo "  make bench-cpp        Run C++17 real-time multi-agent scaling benchmark"
	@echo "  make bench-regression Run Python 9-scenario system regression suite"
	@echo "  make clean            Remove C++ build directory and Python caches"

build-cpp:
	cmake -S cpp -B $(CPP_BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(CPP_BUILD_DIR) -j

test-cpp: build-cpp
	ctest --test-dir $(CPP_BUILD_DIR) --output-on-failure

test-py:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
		$(PYTHON) -m pytest

test: test-cpp test-py

bench-cpp: build-cpp
	./$(CPP_BUILD_DIR)/bench_realtime

bench-regression:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:. $(PYTHON) -m benchmarks.scenario_regression

clean:
	rm -rf $(CPP_BUILD_DIR) .pytest_cache
	find python benchmarks tests -type d -name '__pycache__' -exec rm -rf {} +
