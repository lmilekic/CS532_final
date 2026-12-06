# CS532_final

Memory behavior of ML kernels: how GEMM loop order, data layout, precision and tiling affect cache behavior.

- **Stage 1** (`trace_gen.py`): generates binary memory-access traces for GEMM variants into `output/traces/`. `Systems_project_Section_1.ipynb` is the exploration notebook behind it; it imports `trace_gen.py` and adds correctness checks, visualizations and experiments.
- **Stage 2** (`src/`): C++ cache simulator that reads a trace and reports cache behavior, DRAM traffic, cycle estimates, and optional tensor partitioning and stride-prefetch metrics.
- **Stage 3** (`report.py`): turns the simulator results into tables and charts in a timestamped report directory, compared against the previous run.

## Prerequisites

- **CMake 3.20+ and a C++17 compiler** for building the simulator and running C++ tests. CMake fetches GoogleTest from GitHub during the first configure/build, so that step needs network access.
- **GNU make and Bash** for the convenience commands and full pipeline. On macOS, run `xcode-select --install`; on Debian/Ubuntu/WSL, install `build-essential` and CMake (for example, `sudo apt install build-essential cmake`).
- **Windows:** use an MSYS2 UCRT64 terminal with CMake, GCC, GNU make, Bash, and Python 3.11+ installed; if `make` is unavailable, use `mingw32-make`.
- **Python 3.11 or newer**, or [uv](https://docs.astral.sh/uv/) (recommended). uv downloads Python 3.11 for you. On macOS, the built-in `python3` is usually 3.9, which is too old.

## Setup (one time)

```sh
git clone https://github.com/lmilekic/CS532_final.git
cd CS532_final
make setup
```

`make setup` creates a `.venv/` virtual environment and installs `requirements.txt`. It uses uv if installed; otherwise it looks for Python 3.11+ on your PATH (or the Windows `py -3` launcher). To choose an interpreter explicitly, run `PYTHON=python3.12 make setup`.

The C++ build and tests can also be run directly with CMake. On Linux, macOS, and WSL:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows, run from an MSYS2 MinGW terminal and specify its generator:

```sh
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build
ctest --test-dir build --output-on-failure
```

If a build directory was previously configured with a different generator (for example, `NMake Makefiles`), configure a new build directory; CMake cannot change generators in an existing build tree.

The Makefile pipeline also supports Windows when run from an MSYS2 MinGW terminal (such as UCRT64). It uses a separate `build/msys2-<environment>/` directory and handles the Windows `.venv/Scripts/python.exe` and simulator executable layouts. Linux, macOS, and WSL use CMake's default generator unless `CMAKE_GENERATOR` is set explicitly.

## Run the full pipeline

```sh
make pipeline
```

In MSYS2 UCRT64, use `mingw32-make pipeline` if `make` is not installed (`mingw32-make setup` for the one-time setup).

This takes well under a minute and:

1. Runs `trace_gen.py` to generate traces in `output/traces/` (replacing any old ones).
2. Builds the simulator and runs its unit tests.
3. Simulates every trace at cache sizes of 512 B, 1 KB, 2 KB and 4 KB.
4. Writes all results to **`output/results.csv`**, one row per trace × cache size.
5. Runs `report.py`, which writes a report to **`output/reports/<timestamp>/`** and prints a hit-rate table, plus what changed since the previous report.

Options (the environment variables also work with `make pipeline`):

```sh
./scripts/run_pipeline.sh --skip-traces                        # reuse existing traces
TRACE_ARGS="--sizes 32 64" ./scripts/run_pipeline.sh          # matrix sizes to generate
CACHE_SIZES="1024 4096" ./scripts/run_pipeline.sh              # cache sizes in bytes
./scripts/run_pipeline.sh --help                             # all options
SIM_ARGS="--assoc 4 --policy fifo --flush" ./scripts/run_pipeline.sh
REPORT_LABEL=assoc4 SIM_ARGS="--assoc 4" make pipeline        # tag the report directory
./scripts/run_pipeline.sh --no-report                        # skip step 5
```

To try a change, run `make pipeline`, change one setting or some code, and run it again. The second report's summary starts with what changed: settings and git commit, then hit-rate and DRAM-traffic deltas for every trace × cache size.

Why such small caches? The default matrices are 32×32, so all three together are only 12 KB of fp32. At 8 KB and above, almost every trace shows only compulsory misses, so the default sizes stay at or below 4 KB. With the default 8-way associativity, 512 B is the smallest valid size. To model realistic cache sizes, generate larger matrices with `TRACE_ARGS="--sizes 64 128"`. 64 or 128 is practical. 512 exceeds the generator's 1 GB trace limit and would take hours to generate in Python.

## Run the parameter sweep

```sh
make sweep
```

`make pipeline` simulates one hardware configuration. `make sweep` runs a fixed set of named experiments, each varying one or two software or hardware settings around a shared baseline. It writes the results, figures and a summary to **`output/sweeps/<timestamp>/`**. The default sweep (64×64 matrices) takes a few seconds once traces exist.

| Experiment | Varies | Question |
|---|---|---|
| `sw_vs_cache` | every software variant × cache size | How does each software choice's DRAM traffic scale with capacity? |
| `tile_vs_cache` | tile size × cache size | Where does tiling hit diminishing returns? |
| `line_size` | line size × cache size | Spatial locality vs pollution per access pattern |
| `assoc_policy` | associativity × replacement policy | How many conflict misses do more ways remove; does policy matter? |
| `prefetch` | prefetch distance × cache size, per loop order | Prefetch accuracy, coverage and timeliness |
| `layout_order` | loop order × layout | How do layout and loop order interact? |
| `precision_line` | precision × line size | Does narrower data interact with line size? |
| `sw_vs_hw` | each single software change × each single hardware change | Which change buys the most DRAM and stall reduction? |

```sh
make sweep SWEEP_ARGS="--sizes 64 128 --label writeup"    # the run for the write-up
make sweep SWEEP_ARGS="--experiments sw_vs_hw prefetch"  # only some experiments
.venv/bin/python sweep.py --list                         # list the experiments
.venv/bin/python sweep.py --analyze output/sweeps/<dir>  # redo figures and summary only
.venv/bin/python sweep.py --help                         # all options
```

Each sweep directory holds:

| File | Contents |
|---|---|
| `results.csv` | One row per experiment × trace × hardware setting: `experiment`, `n`, `hw_change`, then the simulator's CSV columns |
| `run_info.json` | Git commit, matrix sizes, experiment questions, runs skipped for invalid cache geometry, timing |
| `figures/` | The charts (seaborn heatmaps, roofline, 3C breakdowns, prefetch efficiency, …) |
| `summary.md` | Per experiment: its question, figures, tables, and mechanical observations such as the largest single gain and where gains fall below 10% |

**Baseline hardware**, used for every setting an experiment doesn't vary: 64 B lines, 8-way, LRU, no prefetch, default timing, and `--flush` always on, so dirty lines left at the end count as DRAM writes. Cache sizes scale with the matrix size N: experiments that sweep capacity use powers of two from N²/2 to 8·N² bytes (the fp32 footprint is 12·N²), and experiments that hold it fixed use 2·N². Combinations the simulator rejects (for example a 128 B line in a 512 B, 8-way cache) are skipped with a warning.

Traces are shared between sweeps in `output/sweeps/traces/` and regenerated when `trace_gen.py` is newer than they are. Tiled traces with a blocked layout use the tile size as the block size.

To add an experiment, add an `Experiment` to `EXPERIMENTS` in `sweep_experiments.py` (its traces and the hardware overrides it varies) and figure and note functions to `FIGURES` and `NOTES` in `sweep_analysis.py`. Tests: `.venv/bin/python -m pytest tests/test_sweep.py`.

Known limitation: the simulator's stride prefetcher resets on repeated accesses to the same cache line, so it never triggers on unit-stride streams (the ikj and kij loop orders). The summary notes this where it applies.

## All commands

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install Python dependencies (one time) |
| `make pipeline` | Full end-to-end run: traces → simulator → `output/results.csv` → report |
| `make report` | Generate a report from the existing `output/results.csv` |
| `make sweep` | Run the parameter-sweep experiments → `output/sweeps/<timestamp>/` (options via `SWEEP_ARGS`) |
| `make traces` | Run only `trace_gen.py` (Stage 1) |
| `make notebook` | Execute the notebook end to end; executed copy saved to `output/` |
| `make` | Build the simulator (to `build/msys2-<environment>/` in MSYS2) |
| `make test` | Build and run the C++ unit tests |
| `make clean` | Delete the active Makefile build directory |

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

Options: `--size`, `--line`, `--assoc` (cache geometry, in bytes and ways), `--hit-latency`, `--miss-penalty`, `--dram-bandwidth` (bytes/cycle), `--split-buffers`, `--weight-ways`, `--bypass-output`, `--prefetch`, `--prefetch-distance`, `--policy lru|fifo|random`, `--flush`, `--json` / `--csv` / `--no-header`, and `--dump N`. Numeric options require unsigned decimal values; negative values and trailing non-numeric characters are rejected. `--no-header` only affects CSV output; it is ignored for text and JSON output.

Cache geometry requires a power-of-two line size, positive associativity, a capacity divisible by `line_size * associativity`, and a power-of-two set count. Cache capacity and associativity themselves do not need to be powers of two.

The cycle model charges each cache-line lookup its hit latency (default 1 cycle). A demand miss adds the configured miss penalty (default 100 cycles) and serialized DRAM transfer time, calculated as `ceil(transferred bytes / bandwidth)` (default 16 bytes/cycle); dirty writebacks and end-of-run flushes also consume bandwidth. A `flush()` call charges the miss latency once if it writes any dirty lines, in addition to the transfer service time for each line. `total_cycles` includes lookup and demand-stall cycles; `memory_stall_cycles` includes demand miss penalty, queue wait, transfer service, and waits for not-ready prefetched lines, but excludes hit lookup latency and overlapped prefetch work. Demand requests are single-issue. A stride prefetch is issued at the lookup that detects it and reserves work on the same serialized DRAM queue. The triggering demand miss reserves its transfer before the prefetch, so the prefetch queues behind that miss; later demand traffic queues behind already-reserved prefetch traffic. Prefetch work overlaps the triggering miss latency rather than adding an immediate stall. A later demand that reaches the prefetched line before it is ready waits for the remaining readiness time. Outstanding prefetches are not drained after the final demand/flush.

`--split-buffers` partitions miss allocations between activation tag 1 and weight tag 2; by default each receives half the ways. `--weight-ways N` selects the weight partition size and enables splitting. Activation and weight lookups and prefetch duplicate checks are restricted to their assigned ways, so the same physical address may occupy a line in each partition and a cross-partition access misses independently. Other tags, including tag 0 and output tag 3 when not bypassed, use all ways and can access or evict lines from either partition; use `--bypass-output` to keep streaming output from doing so. Bypassed output accesses count as misses but are excluded from the 3C breakdown and transfer only the requested bytes. Consequently, `read_misses + write_misses - bypass_misses` equals the sum of 3C categories. The 3C classifier uses a unified fully-associative LRU shadow cache with the same total line capacity (`cache_size / line_size`), regardless of whether the simulated cache uses LRU, FIFO, Random, or tensor-way partitioning. Thus, partition-induced misses can be classified as conflict misses. CSV/JSON output includes the active settings, `flush_at_end`, and bypass counters.

`total_requests`, `request_hits`, and `request_misses` count original memory requests. `line_accesses`, `read_hits`, `write_hits`, `read_misses`, and `write_misses` count the cache-line lookups into which each request is split; a single request can contribute multiple line accesses.

`--prefetch` enables a stride prefetcher keyed by core and tensor tag. It begins prefetching after observing two consecutive equal nonzero strides; `--prefetch-distance N` changes the lookahead in cache lines and also enables it. Prefetches are ready after their queued DRAM transfer plus the miss penalty. A **useful prefetch** is an issued prefetch whose line is later accessed by demand; it is counted once, even if the line was not ready in time. **Accuracy** is useful prefetches / issued prefetches, so unused or evicted-before-use prefetches lower accuracy. **Coverage** is useful prefetches / (non-bypass demand misses + useful prefetches), where non-bypass demand misses are `read_misses + write_misses - bypass_misses`. **Timeliness** is the mean signed cycle lead at demand use across useful prefetches: demand cycles after readiness are positive (early), and cycles waited for readiness are negative (late). JSON/CSV also report late-use count and accumulated lateness. Pending lines may be evicted before becoming ready; their eventual fills are discarded, but their DRAM traffic remains counted. 3C categories describe observed demand misses under the run's prefetch setting, not a prefetch-independent baseline.

This is a trace-driven cache and memory-system model, not a cycle-accurate CPU simulator. It does not model out-of-order execution, multiple outstanding demand misses, branch prediction, cache coherence, or detailed DRAM bank and row-buffer behavior. Its timing results should therefore be interpreted as estimates under the configured serialized-demand and bandwidth assumptions, not as full-processor execution time.

### Report (Stage 3)

```sh
.venv/bin/python report.py                                   # reads output/results.csv
.venv/bin/python report.py --label baseline                  # output/reports/<timestamp>_baseline/
.venv/bin/python report.py --compare output/reports/<dir>    # compare with a specific report
.venv/bin/python report.py --no-compare
.venv/bin/python report.py --peak-flops 32                  # assumed compute peak for the roofline
.venv/bin/python report.py --help                            # all options
```

Each report directory contains:

| File | Contents |
|---|---|
| `summary.md` | Run settings, changes since the previous report, best and worst traces per cache size, per-experiment tables (loop order, layout, precision, tiling), and a detail table for the largest cache. With `--bypass-output` or `--prefetch`, also bypassed bytes and prefetch accuracy, coverage and timeliness |
| `charts/*.png` | Hit rate, DRAM traffic and cycles per access vs cache size per experiment, hit-rate heatmap, 3C miss breakdown, roofline, prefetcher efficiency (only with `--prefetch`), and hit-rate change vs the previous report |
| `metrics.csv` | Every result row plus derived metrics (hit rates, miss shares, DRAM traffic vs the compulsory-only minimum, FLOPs per DRAM byte, cycles per access, share of cycles stalled on memory, attained FLOPs per cycle) |
| `comparison.csv` | Per trace × cache size deltas vs the previous report |
| `results.csv`, `run_info.json` | The raw simulator output and run settings (git commit, cache geometry, pipeline options), used by later comparisons |

Cycle figures come from the simulator's `total_cycles` and `memory_stall_cycles`, which already include hit latency, miss penalty, DRAM bandwidth, write-backs and late prefetches. To change the timing model, pass the simulator's timing options through `SIM_ARGS`.

The roofline plots attained FLOPs per cycle (2N³ / `total_cycles`) against FLOPs per DRAM byte, under the ceiling `min(peak, DRAM bandwidth × intensity)`. The simulator models no compute, so the peak is an assumption set with `--peak-flops` (default 16 FLOPs/cycle). Because every cache-line access costs at least the hit latency and GEMM makes about one line access per FLOP, points stay near or below 1 FLOP/cycle even with a perfect cache.

One results file must hold one simulator configuration: `report.py` stops if a trace and cache size appear more than once. To compare configurations (for example prefetch off vs on), run the pipeline once per configuration; the second report's summary lists the changed settings, including the tensor and prefetch options.

### Trace format

Each record is 16 bytes in little-endian byte order, matching the C++ `TraceEntry` struct in `src/cache.h`; the simulator explicitly decodes those bytes, so host endianness does not change their interpretation. Trace files must have a byte length divisible by 16; truncated records and opcodes other than `0`, `1`, `R`, `r`, `W`, or `w` are rejected. Access sizes must be nonzero, and each address range must remain within the 64-bit address space.

| Field | Type | Meaning |
|---|---|---|
| `address` | u64 | Byte address |
| `op` | u8 | 0, `R`, or `r` = read; 1, `W`, or `w` = write |
| `core_id` | u8 | Core identifier (always 0 for now) |
| `size` | u16 | Access size in bytes |
| `tensor_tag` | u32 | 1 = A, 2 = B, 3 = C |

In Python `struct` terms this is `"<QBBHI"`. If you change it, update both `RECORD_FORMAT` in `trace_gen.py` and `TraceEntry`.
