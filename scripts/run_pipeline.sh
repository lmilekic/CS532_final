#!/usr/bin/env bash
# End-to-end pipeline:
#   1. Stage 1: run mlcache.trace_gen to generate traces in TRACE_DIR
#   2. Build and unit-test the Stage 2 cache simulator
#   3. Run every trace through the simulator for each cache size
#   4. Collect all results into output/results.csv
#   5. Run mlcache.report: tables + charts in a timestamped output/reports/ directory
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_pipeline.sh [--preset light|full] [--skip-traces | --traces-only] [--no-report] [--help]

  --preset light|full  Workload and cache sweep preset (default: light)
  --skip-traces     Reuse existing traces in output/traces/ (skip step 1)
  --traces-only     Only regenerate traces (step 1)
  --no-report       Don't generate a report from the results
  --help            Show this message

Environment:
  GEMM_CACHE_SIZES   Override GEMM cache sizes for every matrix size
  CONV_CACHE_SIZES   Override convolution cache sizes
  CACHE_SIZES        Override both sweeps (legacy shared setting)
  SIM_ARGS     Extra simulator options, e.g. "--assoc 4 --policy fifo --flush"
  TRACE_ARGS   Override preset trace sizes, e.g. "--sizes 32 64 128 --conv-sizes 32"
  TRACE_DIR    Trace directory (default: "output/traces")
  RESULTS_FILE CSV output path (default: "output/results.csv")
  REPORTS_DIR  Report directory (default: "output/reports")
  REPORT_LABEL Suffix for the report directory name, e.g. "assoc4"

mlcache.trace_gen and mlcache.report always run with the .venv Python (create it with 'make setup').
EOF
}

run_traces=1
run_sim=1
run_report=1
preset="${PIPELINE_PRESET:-light}"
while (($#)); do
    case "$1" in
        --preset)
            if (($# < 2)); then
                echo "Error: --preset requires light or full." >&2
                exit 2
            fi
            preset="$2"
            shift 2
            ;;
        --preset=*)
            preset="${1#*=}"
            shift
            ;;
        --skip-traces)   run_traces=0; shift ;;
        --traces-only)   run_sim=0; shift ;;
        --no-report)     run_report=0; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "Error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    esac
done
case "$preset" in
    light)
        default_trace_args="--sizes 32 --conv-sizes 32"
        ;;
    full)
        default_trace_args="--sizes 32 64 128 --conv-sizes 32"
        ;;
    *)
        echo "Error: preset must be 'light' or 'full', got '$preset'." >&2
        exit 2
        ;;
esac
if (( !run_traces && !run_sim )); then
    echo "Error: --skip-traces and --traces-only together leave nothing to do." >&2
    exit 2
fi

cd "$(dirname "$0")/.."

TRACE_DIR="${TRACE_DIR:-output/traces}"
REPORTS_DIR="${REPORTS_DIR:-output/reports}"
RESULTS="${RESULTS_FILE:-output/results.csv}"
if [[ -x .venv/bin/python ]]; then
    VENV_PYTHON=".venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
    VENV_PYTHON=".venv/Scripts/python.exe"
else
    VENV_PYTHON=""
fi
GEMM_CACHE_SIZES="${GEMM_CACHE_SIZES:-}"
CONV_CACHE_SIZES="${CONV_CACHE_SIZES:-}"
CACHE_SIZES="${CACHE_SIZES:-}"
SIM_ARGS="${SIM_ARGS:-}"
TRACE_ARGS="${TRACE_ARGS:-$default_trace_args}"
REPORT_LABEL="${REPORT_LABEL:-}"

if (( run_traces )); then
    echo "==> Stage 1: generating traces"
    if [[ -z "$VENV_PYTHON" ]]; then
        echo "Error: .venv Python not found. Run 'make setup' first (see README)." >&2
        exit 1
    fi
    # Clear old traces so stale files from a previous configuration aren't simulated.
    rm -f "$TRACE_DIR"/*.bin
    # shellcheck disable=SC2086
    "$VENV_PYTHON" -m mlcache.trace_gen --out-dir "$TRACE_DIR" $TRACE_ARGS
fi

shopt -s nullglob
traces=("$TRACE_DIR"/*.bin)
if (( ${#traces[@]} == 0 )); then
    if (( run_traces )); then
        echo "Error: mlcache.trace_gen ran but wrote no traces to $TRACE_DIR." >&2
    else
        echo "Error: no traces found in $TRACE_DIR. Run without --skip-traces." >&2
    fi
    exit 1
fi
(( run_sim )) || { echo "==> Done: ${#traces[@]} traces written to $TRACE_DIR"; exit 0; }

echo "==> Stage 2: building and testing the cache simulator"
if [[ -n "${MAKE:-}" ]]; then
    make_command="$MAKE"
elif command -v make >/dev/null 2>&1; then
    make_command=make
elif command -v mingw32-make >/dev/null 2>&1; then
    make_command=mingw32-make
else
    echo "Error: GNU make was not found. Install make or mingw32-make." >&2
    exit 1
fi
"$make_command" --no-print-directory all test

echo "==> Simulating ${#traces[@]} traces"
echo "    Preset: $preset"
echo "    GEMM cache sizes: ${GEMM_CACHE_SIZES:-${CACHE_SIZES:-matrix-size-scaled defaults}}"
echo "    Convolution cache sizes: ${CONV_CACHE_SIZES:-${CACHE_SIZES:-512 1024 2048 4096 8192 16384 32768 65536}}"
# Write to a temp file and only replace results.csv if every run succeeds.
tmp="$RESULTS.tmp"
trap 'rm -f "$tmp"' EXIT
header=1
: > "$tmp"
BUILD_DIR="${BUILD:-build}"
SIMULATOR="${BUILD_DIR}/cache_sim"
if [[ -x "${SIMULATOR}.exe" ]]; then
    SIMULATOR="${SIMULATOR}.exe"
fi
for trace in "${traces[@]}"; do
    trace_name="${trace##*/}"
    if [[ "$trace_name" == conv_* ]]; then
        trace_cache_sizes="${CONV_CACHE_SIZES:-${CACHE_SIZES:-512 1024 2048 4096 8192 16384 32768 65536}}"
    else
        if [[ -n "$GEMM_CACHE_SIZES" ]]; then
            trace_cache_sizes="$GEMM_CACHE_SIZES"
        elif [[ -n "$CACHE_SIZES" ]]; then
            trace_cache_sizes="$CACHE_SIZES"
        else
            matrix_size="${trace_name#gemm_}"
            matrix_size="${matrix_size%%_*}"
            case "$matrix_size" in
                32) trace_cache_sizes="512 1024 2048 4096" ;;
                64) trace_cache_sizes="512 1024 2048 4096 8192 16384 32768 65536" ;;
                128) trace_cache_sizes="512 1024 2048 4096 8192 16384 32768 65536 131072 262144" ;;
                *) trace_cache_sizes="512 1024 2048 4096" ;;
            esac
        fi
    fi
    # Intentional word splitting: cache sizes are supplied as a space-separated list.
    for size in $trace_cache_sizes; do
        flags=(--trace "$trace" --size "$size" --csv)
        (( header )) || flags+=(--no-header)
        # shellcheck disable=SC2086
        "$SIMULATOR" "${flags[@]}" $SIM_ARGS >> "$tmp"
        header=0
    done
done

mv "$tmp" "$RESULTS"
echo "==> Done: $(( $(wc -l < "$RESULTS") - 1 )) result rows written to $RESULTS"

if (( run_report )); then
    echo "==> Generating report"
    if [[ -z "$VENV_PYTHON" ]]; then
        echo "Error: .venv Python not found. Run 'make setup' first, or pass --no-report." >&2
        exit 1
    fi
    report_flags=(--results "$RESULTS" --reports-dir "$REPORTS_DIR"
                  --meta "PIPELINE_PRESET=$preset"
                  --meta "GEMM_CACHE_SIZES=${GEMM_CACHE_SIZES:-${CACHE_SIZES:-size-scaled defaults}}"
                  --meta "CONV_CACHE_SIZES=${CONV_CACHE_SIZES:-${CACHE_SIZES:-512 1024 2048 4096 8192 16384 32768 65536}}"
                  --meta "SIM_ARGS=$SIM_ARGS")
    # With --skip-traces, the TRACE_ARGS that made the traces aren't known.
    if (( run_traces )); then
        report_flags+=(--meta "TRACE_ARGS=$TRACE_ARGS")
    else
        report_flags+=(--meta "TRACE_ARGS=(reused existing traces)")
    fi
    [[ -n "$REPORT_LABEL" ]] && report_flags+=(--label "$REPORT_LABEL")
    "$VENV_PYTHON" -m mlcache.report "${report_flags[@]}"
fi
