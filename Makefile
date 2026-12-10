.DEFAULT_GOAL := all

CMAKE ?= cmake

ifneq ($(filter UCRT64 MINGW64 MINGW32 CLANG64 CLANGARM64,$(MSYSTEM)),)
SHELL := bash
.SHELLFLAGS := -c
BUILD ?= build/msys2-$(MSYSTEM)
CMAKE_GENERATOR ?= MinGW Makefiles
VENV_PYTHON := .venv/Scripts/python.exe
else
BUILD ?= build
VENV_PYTHON := .venv/bin/python
endif

CMAKE_CACHE := $(BUILD)/CMakeCache.txt
export BUILD MAKE

.PHONY: all setup test traces notebook pipeline report sweep clean

all: $(CMAKE_CACHE)
	$(CMAKE) --build "$(BUILD)" --target cache_sim

$(CMAKE_CACHE): CMakeLists.txt src/cache.cpp src/cache.h tests/test_cache.cpp
	$(CMAKE) -S . -B "$(BUILD)" $(if $(CMAKE_GENERATOR),-G "$(CMAKE_GENERATOR)") -DBUILD_TESTING=ON

# One-time: create .venv (Python 3.11+) and install requirements.txt
setup:
	bash ./scripts/setup.sh

# Run the C++ unit tests
test: $(CMAKE_CACHE)
	$(CMAKE) --build "$(BUILD)" --target test_cache
	ctest --test-dir "$(BUILD)" --output-on-failure

# Stage 1: run mlcache.trace_gen to (re)generate output/traces/*.bin
traces:
	bash ./scripts/run_pipeline.sh --traces-only

# Execute the exploration notebook end to end; the executed copy goes to output/
notebook:
	"$(VENV_PYTHON)" -m nbconvert --to notebook --execute \
		--output-dir output --output Systems_project_Section_1.executed.ipynb \
		notebooks/Systems_project_Section_1.ipynb

# Full pipeline: traces -> simulator -> output/results.csv
pipeline:
	bash ./scripts/run_pipeline.sh $(PIPELINE_ARGS)

# Report on the existing output/results.csv (timestamped dir in output/reports/)
report:
	"$(VENV_PYTHON)" -m mlcache.report

# Parameter sweep: experiments in mlcache/sweep_experiments.py -> output/sweeps/<timestamp>/
# e.g. make sweep SWEEP_ARGS="--sizes 64 128 --label writeup"
sweep:
	"$(VENV_PYTHON)" -m mlcache.sweep $(SWEEP_ARGS)

clean:
	$(CMAKE) -E rm -rf "$(BUILD)"
