.DEFAULT_GOAL := all

CMAKE ?= cmake
BUILD := build
CMAKE_CACHE := $(BUILD)/CMakeCache.txt

.PHONY: all setup test traces notebook pipeline clean

all: $(CMAKE_CACHE)
	$(CMAKE) --build $(BUILD) --target cache_sim

$(CMAKE_CACHE): CMakeLists.txt src/cache.cpp src/cache.h tests/test_cache.cpp
	$(CMAKE) -S . -B $(BUILD) -DBUILD_TESTING=ON

# One-time: create .venv (Python 3.11+) and install requirements.txt
setup:
	./scripts/setup.sh

# Run the C++ unit tests
test: $(CMAKE_CACHE)
	$(CMAKE) --build $(BUILD) --target test_cache
	ctest --test-dir $(BUILD) --output-on-failure

# Stage 1: run trace_gen.py to (re)generate output/traces/*.bin
traces:
	./scripts/run_pipeline.sh --traces-only

# Execute the exploration notebook end to end; the executed copy goes to output/
notebook:
	.venv/bin/python -m nbconvert --to notebook --execute \
		--output-dir output --output Systems_project_Section_1.executed.ipynb \
		Systems_project_Section_1.ipynb

# Full pipeline: traces -> simulator -> output/results.csv
pipeline:
	./scripts/run_pipeline.sh

clean:
	$(CMAKE) -E rm -rf $(BUILD)
