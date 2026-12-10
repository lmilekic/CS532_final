# MLCacheSim: Cache Simulator for ML Kernels

Memory behavior of ML kernels: how GEMM loop order, data layout, precision and tiling, plus convolution channel counts and activation layout, affect cache behavior.

- **Stage 1** (`mlcache/trace_gen.py`, `mlcache/conv_kernel.py`): generates binary memory-access traces for GEMM variants and single- and multi-channel valid 2D convolution into `output/traces/`. `notebooks/Systems_project_Section_1.ipynb` is the exploration notebook behind it; it imports the Python kernel and trace-generation modules and adds correctness checks, visualizations and experiments.
- **Stage 2** (`src/`): C++ cache simulator that reads a trace and reports cache behavior, DRAM traffic, cycle estimates, and optional tensor partitioning and stride-prefetch metrics.
- **Stage 3** (`mlcache/report.py`): turns the simulator results into tables and charts in a timestamped report directory, compared against the previous run.

## Repository layout

- `mlcache/` — Python trace generators, report tools, and sweep modules.
- `src/` — C++ cache simulator.
- `tests/` — Python and C++ tests.
- `notebooks/` — Jupyter exploration notebook.
- `scripts/` — setup and pipeline shell scripts.
- `build/` and `output/` — generated build and experiment results.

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

1. Runs `mlcache.trace_gen` to generate traces in `output/traces/` (replacing any old ones).
2. Builds the simulator and runs its unit tests.
3. Simulates every trace at cache sizes of 512 B, 1 KB, 2 KB and 4 KB.
4. Writes all results to **`output/results.csv`**, one row per trace × cache size.
5. Runs `mlcache.report`, which writes a report to **`output/reports/<timestamp>/`** and prints a hit-rate table, plus what changed since the previous report.

Options (the environment variables also work with `make pipeline`):

```sh
./scripts/run_pipeline.sh --skip-traces                        # reuse existing traces
TRACE_ARGS="--sizes 32 64" ./scripts/run_pipeline.sh          # matrix sizes to generate
GEMM_CACHE_SIZES="512 1024 2048 4096" ./scripts/run_pipeline.sh
CONV_CACHE_SIZES="4096 8192 16384 32768 65536" ./scripts/run_pipeline.sh
CACHE_SIZES="1024 4096" ./scripts/run_pipeline.sh              # override both sweeps
make pipeline PIPELINE_ARGS="--preset full"                    # full 32/64/128 GEMM sweep
./scripts/run_pipeline.sh --help                             # all options
SIM_ARGS="--assoc 4 --policy fifo --flush" ./scripts/run_pipeline.sh
REPORT_LABEL=assoc4 SIM_ARGS="--assoc 4" make pipeline        # tag the report directory
./scripts/run_pipeline.sh --no-report                        # skip step 5
```

`TRACE_DIR`, `RESULTS_FILE`, and `REPORTS_DIR` can redirect generated traces, simulator CSV, and report files independently—for example, to keep a full-preset run outside the repository.

To try a change, run `make pipeline`, change one setting or some code, and run it again. The second report's summary starts with what changed: settings and git commit, then hit-rate and DRAM-traffic deltas for every trace × cache size.

The default `light` preset runs 32×32 GEMM and convolution. The `full` preset runs GEMM at 32×32, 64×64 and 128×128 while keeping convolution at 32×32. GEMM cache sweeps scale with matrix size: 512 B–4 KB for N=32, 512 B–64 KB for N=64, and 512 B–256 KB for N=128. These ranges span the FP32 A/B/C footprints (12, 48 and 192 KiB respectively); convolution uses 512 B–64 KB for its 20–37 KB tensor footprints. The complete N=128 GEMM variant set produces roughly 835 MiB of traces, so use `light` for quick iterations. `GEMM_CACHE_SIZES` overrides the matrix-scaled GEMM ranges; `CONV_CACHE_SIZES` overrides the convolution sweep. The legacy `CACHE_SIZES` setting overrides both. With the default 8-way associativity and 64 B lines, 512 B is the smallest valid size.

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
| `split_buffers` | shared cache vs 2/4/6 weight ways | How does tensor-way partitioning affect traffic and stalls? |
| `output_bypass` | cached vs bypassed outputs | Does bypassing output writes reduce cache pollution, traffic, or stalls? |
| `flush` | final flush off vs on | How much dirty-line writeback is left at trace end? |
| `timing` | hit latency, miss penalty, and DRAM bandwidth varied one at a time | How sensitive are modeled cycles to timing assumptions? |

```sh
make sweep SWEEP_ARGS="--sizes 64 128 --label writeup"    # the run for the write-up
make sweep SWEEP_ARGS="--experiments sw_vs_hw prefetch"  # only some experiments
.venv/bin/python -m mlcache.sweep --list                         # list the experiments
.venv/bin/python -m mlcache.sweep --analyze output/sweeps/<dir>  # redo figures and summary only
.venv/bin/python -m mlcache.sweep --help                         # all options
```

Each sweep directory holds:

| File | Contents |
|---|---|
| `results.csv` | One row per experiment × trace × hardware setting: `experiment`, `n`, `hw_change`, then the simulator's CSV columns |
| `run_info.json` | Git commit, matrix sizes, experiment questions, runs skipped for invalid cache geometry, timing |
| `figures/` | The charts (seaborn heatmaps, roofline, 3C breakdowns, prefetch efficiency, …) |
| `summary.md` | Per experiment: its question, figures, tables, and mechanical observations such as the largest single gain and where gains fall below 10% |

**Baseline hardware**, used for every setting an experiment doesn't vary: 64 B lines, 8-way, LRU, no prefetch, default timing, and final flush enabled. Hardware-focused comparisons cover untiled and tiled 16×16 GEMM traces plus 32×32, 4-input-channel/4-output-channel convolution traces in NCHW and NHWC. The convolution traces participate in line-size, replacement-policy, prefetch-distance, split-buffer, output-bypass, flush, and timing comparisons; the new feature comparisons use a 32 KiB cache (the 128×128 GEMM baseline capacity) across both kernel types. Split-buffer experiments vary weight allocation while keeping the total cache at 8 ways. Timing parameters are varied independently around the default (hit latency 1 cycle, miss penalty 100 cycles, DRAM bandwidth 16 B/cycle). The flush-off result excludes dirty lines still resident at trace end, so compare it as an end-of-trace writeback accounting control, not as a complete writeback-inclusive workload. Cache sizes scale with the matrix size N: experiments that sweep capacity use powers of two from N²/2 to 8·N² bytes (the fp32 footprint is 12·N²), and experiments that hold it fixed use 2·N². Combinations the simulator rejects (for example a 128 B line in a 512 B, 8-way cache) are skipped with a warning.

The output/debug switches (`--json`, `--csv`, `--no-header`, `--dump`) do not change cache behavior and are not performance-sweep axes; CSV is used for sweep collection, while the switches can be validated independently.

Traces are shared between sweeps in `output/sweeps/traces/` and regenerated when `mlcache/trace_gen.py` is newer than they are. Tiled traces with a blocked layout use the tile size as the block size.

To add an experiment, add an `Experiment` to `EXPERIMENTS` in `mlcache/sweep_experiments.py` (its traces and the hardware overrides it varies) and figure and note functions to `FIGURES` and `NOTES` in `mlcache/sweep_analysis.py`.

Known limitation: the simulator's stride prefetcher resets on repeated accesses to the same cache line, so it never triggers on unit-stride streams (the ikj and kij loop orders). The summary notes this where it applies.

## All commands

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install Python dependencies (one time) |
| `make pipeline` | Full end-to-end run: traces → simulator → `output/results.csv` → report |
| `make report` | Generate a report from the existing `output/results.csv` |
| `make sweep` | Run the parameter-sweep experiments → `output/sweeps/<timestamp>/` (options via `SWEEP_ARGS`) |
| `make traces` | Run only `mlcache.trace_gen` (Stage 1) |
| `make notebook` | Execute the notebook end to end; executed copy saved to `output/` |
| `make` | Build the simulator (to `build/msys2-<environment>/` in MSYS2) |
| `make test` | Build and run the C++ unit tests |
| `make clean` | Delete the active Makefile build directory |

## Working with the pieces individually

### Trace generators (Stage 1)

```sh
.venv/bin/python -m mlcache.trace_gen                              # GEMM and convolution traces in output/traces/
.venv/bin/python -m mlcache.trace_gen --sizes 32 64 --out-dir some/dir
.venv/bin/python -m mlcache.trace_gen --sizes 32 64 128 --conv-sizes 32
.venv/bin/python -m mlcache.conv_kernel --sizes 32 64               # convolution traces only
.venv/bin/python -m mlcache.conv_kernel --sizes 32 --kernel-size 5 --precision fp16
```

GEMM trace configurations live in `trace_configs()` in `mlcache/trace_gen.py`; that combined exporter also writes the legacy single-channel 1×1, 3×3 and 5×5 convolution traces and, when convolution size 32 is selected, curated multi-channel comparisons: Cin=4/8 with Cout=1 in NCHW, plus Cin=4/Cout=4 in NCHW and NHWC. `mlcache/conv_kernel.py` contains the numeric kernel and reusable trace-generation functions; its standalone CLI writes the selected single-channel filter configuration. The multi-channel traces model valid CNN-style cross-correlation (no padding, stride 1, and no filter flip), with OIHW weights and one FP32 output write per output element. NCHW and NHWC use the same logical traversal, so the layout comparison changes physical addresses, not loop order. Input/weight trace precision does not change the FP32 reference arithmetic. All convolution traces use the existing binary format and tensor tags and can be passed directly to the Stage 2 simulator. The default GEMM cache ranges scale from 512 B–4 KB (N=32), 512 B–64 KB (N=64), to 512 B–256 KB (N=128); convolution sweeps 512 B–64 KB.

### Notebook

The notebook imports the trace-generation code from `mlcache/trace_gen.py` and the convolution kernel from `mlcache/conv_kernel.py`, so change those files and use the notebook for exploring and validating them.

To run it interactively, open `notebooks/Systems_project_Section_1.ipynb` in VS Code or JupyterLab and select `.venv` as the kernel. Run all cells from the top, since later cells depend on earlier ones. A full run takes a few seconds. The notebook doesn't install packages itself; that's what `make setup` is for.

Before committing changes to the notebook, clear its outputs (in VS Code: "Clear All Outputs"; or `.venv/bin/python -m nbconvert --clear-output --inplace notebooks/Systems_project_Section_1.ipynb`). Saved outputs include local file paths and make diffs noisy. To see a run's outputs, run `make notebook` and open `output/Systems_project_Section_1.executed.ipynb`.

It writes two sets of traces:

| Directory | Contents |
|---|---|
| `output/traces/` | The final exported trace set (the same files `mlcache.trace_gen` writes), including GEMM traces, legacy `conv_<size>_valid_<height>x<width>_<precision>.bin` traces, and multi-channel `conv_h<H>_w<W>_cin<Cin>_cout<Cout>_k<Kh>x<Kw>_<layout>_<precision>.bin` traces |
| `traces/` | Intermediate traces from the notebook's experiment sections, plus small test/validation files |

Everything in `output/`, `traces/` and `build/` is generated and git-ignored.

### Simulator (Stage 2)

The simulator reads one trace file per run, given with `--trace`; there's no fixed input directory.

```sh
build/cache_sim --trace output/traces/gemm_32_ijk_row_major_fp32.bin --size 2048
build/cache_sim --trace output/traces/conv_32_valid_3x3_fp32.bin --size 2048
build/cache_sim --trace output/traces/conv_h32_w32_cin4_cout4_k3x3_nhwc_fp32.bin --size 2048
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
.venv/bin/python -m mlcache.report                                   # reads output/results.csv
.venv/bin/python -m mlcache.report --label baseline                  # output/reports/<timestamp>_baseline/
.venv/bin/python -m mlcache.report --compare output/reports/<dir>    # compare with a specific report
.venv/bin/python -m mlcache.report --no-compare
.venv/bin/python -m mlcache.report --peak-flops 32                  # assumed compute peak for the roofline
.venv/bin/python -m mlcache.report --help                            # all options
```

Each report directory contains:

| File | Contents |
|---|---|
| `summary.md` | Run settings (including explicit prefetch, tensor-partition, bypass, and flush status), changes since the previous report, selected metrics tables, and charts. Prefetch detail appears when enabled |
| `charts/*.png` | Hit rate, DRAM traffic and cycles per access vs cache size per experiment, hit-rate heatmap, 3C miss breakdown, roofline, prefetcher efficiency (only with `--prefetch`), and hit-rate change vs the previous report |
| `metrics.csv` | Every simulator CSV field plus parsed workload dimensions and derived metrics (hit rates, miss shares, DRAM traffic vs the compulsory-only minimum, FLOPs per DRAM byte, cycles per access, share of cycles stalled on memory, modeled FLOPs per cycle). The simulator's `trace` column is represented as `trace_name` |
| `comparison.csv` | Per trace × cache size deltas vs the previous report |
| `results.csv`, `run_info.json` | The raw simulator output and run settings (git commit, cache geometry, pipeline options), used by later comparisons |

Cycle figures come from the simulator's `total_cycles` and `memory_stall_cycles`, which already include hit latency, miss penalty, DRAM bandwidth, write-backs and late prefetches. To change the timing model, pass the simulator's timing options through `SIM_ARGS`.

The roofline-style plots show derived FLOPs per modeled cycle (2N³ / `total_cycles`) against derived FLOPs per DRAM byte, under the ceiling `min(peak, DRAM bandwidth × intensity)`. The simulator models no compute, so the peak is an assumption set with `--peak-flops` (default 16 FLOPs/cycle); these are cache-model comparisons, not measured compute throughput. Precision variants change modeled input/weight storage widths and trace addresses; the generator does not simulate FP16/INT8/INT4 arithmetic. Reported FLOPs count the workload's operations independent of storage precision.

One results file must hold one simulator configuration: `mlcache.report` stops if a trace and cache size appear more than once. To compare configurations (for example prefetch off vs on), run the pipeline once per configuration; the second report's summary lists the changed settings, including the tensor and prefetch options.

### Trace format

Each record is 16 bytes in little-endian byte order, matching the C++ `TraceEntry` struct in `src/cache.h`; the simulator explicitly decodes those bytes, so host endianness does not change their interpretation. Trace files must have a byte length divisible by 16; truncated records and opcodes other than `0`, `1`, `R`, `r`, `W`, or `w` are rejected. Access sizes must be nonzero, and each address range must remain within the 64-bit address space.

| Field | Type | Meaning |
|---|---|---|
| `address` | u64 | Byte address |
| `op` | u8 | 0, `R`, or `r` = read; 1, `W`, or `w` = write |
| `core_id` | u8 | Core identifier (always 0 for now) |
| `size` | u16 | Access size in bytes |
| `tensor_tag` | u32 | 1 = A, 2 = B, 3 = C |

In Python `struct` terms this is `"<QBBHI"`. If you change it, update both `RECORD_FORMAT` in `mlcache/trace_gen.py` and `TraceEntry`.
