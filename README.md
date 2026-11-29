# CS532_final

Memory behavior of ML kernels: how GEMM loop order, data layout, precision and tiling affect cache behavior.

- **Stage 1** (`trace_gen.py`): generates binary memory-access traces for GEMM variants into `output/traces/`. `Systems_project_Section_1.ipynb` is the exploration notebook behind it; it imports `trace_gen.py` and adds correctness checks, visualizations and experiments.
- **Stage 2** (`src/`): C++ cache simulator that reads a trace and reports cache behavior, DRAM traffic, cycle estimates, and optional tensor partitioning and stride-prefetch metrics.

## Prerequisites

- **CMake 3.20+ and a C++17 compiler** for building the simulator and running C++ tests. CMake fetches GoogleTest from GitHub during the first configure/build, so that step needs network access.
- **`make` and Bash** for the convenience commands and full pipeline. On macOS, run `xcode-select --install`. On Debian/Ubuntu, run `sudo apt install build-essential cmake`.
- **Python 3.11 or newer**, or [uv](https://docs.astral.sh/uv/) (recommended). uv downloads Python 3.11 for you. On macOS, the built-in `python3` is usually 3.9, which is too old.

## Setup (one time)

```sh
git clone https://github.com/lmilekic/CS532_final.git
cd CS532_final
make setup
```

`make setup` creates a `.venv/` virtual environment and installs `requirements.txt`. It uses uv if installed; otherwise it looks for Python 3.11+ on your PATH. To choose an interpreter explicitly, run `PYTHON=python3.12 make setup`.

The C++ build and tests can also be run directly with CMake, including on Windows:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The full pipeline and Python setup scripts use Bash and `.venv/bin/python`, so those convenience scripts currently target macOS/Linux.

## Run the full pipeline

```sh
make pipeline
```

This takes well under a minute and:

1. Runs `trace_gen.py` to generate traces in `output/traces/` (replacing any old ones).
2. Builds the simulator and runs its unit tests.
3. Simulates every trace at cache sizes of 512 B, 1 KB, 2 KB and 4 KB.
4. Writes all results to **`output/results.csv`**, one row per trace × cache size.

Options (the environment variables also work with `make pipeline`):

```sh
./scripts/run_pipeline.sh --skip-traces                        # reuse existing traces
TRACE_ARGS="--sizes 32 64" ./scripts/run_pipeline.sh          # matrix sizes to generate
CACHE_SIZES="1024 4096" ./scripts/run_pipeline.sh              # cache sizes in bytes
./scripts/run_pipeline.sh --help                             # all options
SIM_ARGS="--assoc 4 --policy fifo --flush" ./scripts/run_pipeline.sh
```

Why such small caches? The default matrices are 32×32, so all three together are only 12 KB of fp32. At 8 KB and above, almost every trace shows only compulsory misses, so the default sizes stay at or below 4 KB. With the default 8-way associativity, 512 B is the smallest valid size. To model realistic cache sizes, generate larger matrices with `TRACE_ARGS="--sizes 64 128"`. 64 or 128 is practical. 512 exceeds the generator's 1 GB trace limit and would take hours to generate in Python.

## All commands

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install Python dependencies (one time) |
| `make pipeline` | Full end-to-end run: traces → simulator → `output/results.csv` |
| `make traces` | Run only `trace_gen.py` (Stage 1) |
| `make notebook` | Execute the notebook end to end; executed copy saved to `output/` |
| `make` | Build the simulator to `build/cache_sim` |
| `make test` | Build and run the C++ unit tests |
| `make clean` | Delete `build/` |

## Working with the pieces individually

### Trace generator (Stage 1)

```sh
.venv/bin/python trace_gen.py                  # writes output/traces/
.venv/bin/python trace_gen.py --sizes 32 64 --out-dir some/dir
```

The set of traces it writes is defined in `trace_configs()` in `trace_gen.py`.

### Notebook

The notebook imports the trace-generation code from `trace_gen.py`, so change that code there and use the notebook for exploring and validating it (it reloads `trace_gen.py` automatically).

To run it interactively, open `Systems_project_Section_1.ipynb` in VS Code or JupyterLab and select `.venv` as the kernel. Run all cells from the top, since later cells depend on earlier ones. A full run takes a few seconds. The notebook doesn't install packages itself; that's what `make setup` is for.

Before committing changes to the notebook, clear its outputs (in VS Code: "Clear All Outputs"; or `.venv/bin/python -m nbconvert --clear-output --inplace Systems_project_Section_1.ipynb`). Saved outputs include local file paths and make diffs noisy. To see a run's outputs, run `make notebook` and open `output/Systems_project_Section_1.executed.ipynb`.

It writes two sets of traces:

| Directory | Contents |
|---|---|
| `output/traces/` | The final exported trace set (the same files `trace_gen.py` writes), named `gemm_<size>_<order>_<layout>_<precision>.bin` and `gemm_<size>_tiled_tile<T>.bin` |
| `traces/` | Intermediate traces from the notebook's experiment sections, plus small test/validation files |

Everything in `output/`, `traces/` and `build/` is generated and git-ignored.

### Simulator (Stage 2)

The simulator reads one trace file per run, given with `--trace`; there's no fixed input directory.

```sh
build/cache_sim --trace output/traces/gemm_32_ijk_row_major_fp32.bin --size 2048
build/cache_sim --help
```

Options: `--size`, `--line`, `--assoc` (cache geometry, in bytes and ways), `--hit-latency`, `--miss-penalty`, `--dram-bandwidth` (bytes/cycle), `--split-buffers`, `--weight-ways`, `--bypass-output`, `--prefetch`, `--prefetch-distance`, `--policy lru|fifo|random`, `--flush`, `--json` / `--csv` / `--no-header`, and `--dump N`.

The cycle model charges each cache-line lookup its hit latency (default 1 cycle). A miss adds the configured miss penalty (default 100 cycles) and serialized DRAM transfer time, calculated as `ceil(transferred bytes / bandwidth)` (default 16 bytes/cycle); dirty writebacks and end-of-run flushes also consume bandwidth. `total_cycles` includes lookup and memory cycles; `memory_stall_cycles` includes miss penalty and DRAM transfer service cycles, but excludes hit lookup latency. This is a single-issue trace model with no compute overlap or multiple outstanding demand accesses.

`--split-buffers` partitions each set's ways between activation tag 1 and weight tag 2; by default each receives half the ways. `--weight-ways N` selects the weight partition size and enables splitting. `--bypass-output` makes output tag 3 accesses bypass allocation; bypassed accesses count as misses but transfer only the requested bytes and cannot evict cached lines. Both policies are opt-in. CSV/JSON output includes the active settings and bypass counters.

`--prefetch` enables a stride prefetcher keyed by core and tensor tag. It begins prefetching after observing two consecutive equal nonzero strides; `--prefetch-distance N` changes the lookahead in cache lines and also enables it. Prefetches count as DRAM reads and consume bandwidth service cycles; their miss latency is assumed to overlap other work. Accuracy is useful prefetches / issued prefetches; coverage is useful prefetches / (demand misses + useful prefetches); timeliness is reported as the mean cycle lead between a fill and its demand use (lower is closer to use). These cycle figures are trace-level approximations, not a compute-overlap model.

### Trace format

Each record is 16 bytes, little-endian, matching the C++ `TraceEntry` struct in `src/cache.h`:

| Field | Type | Meaning |
|---|---|---|
| `address` | u64 | Byte address |
| `op` | u8 | 0 = read, 1 = write |
| `core_id` | u8 | Core identifier (always 0 for now) |
| `size` | u16 | Access size in bytes |
| `tensor_tag` | u32 | 1 = A, 2 = B, 3 = C |

In Python `struct` terms this is `"<QBBHI"`. If you change it, update both `RECORD_FORMAT` in `trace_gen.py` and `TraceEntry`.
