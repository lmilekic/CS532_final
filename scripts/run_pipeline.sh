#!/usr/bin/env bash
# End-to-end pipeline:
#   1. Stage 1: run trace_gen.py to generate traces in output/traces/
#   2. Build and unit-test the Stage 2 cache simulator
#   3. Run every trace through the simulator for each cache size
#   4. Collect all results into output/results.csv
#   5. Run report.py: tables + charts in a timestamped output/reports/ directory
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_pipeline.sh [--skip-traces | --traces-only] [--no-report] [--help]

  --skip-traces     Reuse existing traces in output/traces/ (skip step 1)
  --traces-only     Only regenerate traces (step 1)
  --no-report       Don't generate a report from the results
  --help            Show this message

Environment:
  CACHE_SIZES  Space-separated cache sizes in bytes (default: "512 1024 2048 4096")
  SIM_ARGS     Extra simulator options, e.g. "--assoc 4 --policy fifo --flush"
  TRACE_ARGS   Extra trace_gen.py options, e.g. "--sizes 32 64"
  RESULTS_FILE CSV output path (default: "output/results.csv")
  REPORT_LABEL Suffix for the report directory name, e.g. "assoc4"

trace_gen.py and report.py always run with the .venv Python (create it with 'make setup').
EOF
}

run_traces=1
run_sim=1
run_report=1
for arg in "$@"; do
    case "$arg" in
        --skip-traces)   run_traces=0 ;;
        --traces-only)   run_sim=0 ;;
        --no-report)     run_report=0 ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "Error: unknown option '$arg'" >&2; usage >&2; exit 2 ;;
    esac
done
if (( !run_traces && !run_sim )); then
    echo "Error: --skip-traces and --traces-only together leave nothing to do." >&2
    exit 2
fi

cd "$(dirname "$0")/.."

TRACE_DIR="output/traces"
RESULTS="${RESULTS_FILE:-output/results.csv}"
if [[ -x .venv/bin/python ]]; then
    VENV_PYTHON=".venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
    VENV_PYTHON=".venv/Scripts/python.exe"
else
    VENV_PYTHON=""
fi
CACHE_SIZES="${CACHE_SIZES:-512 1024 2048 4096}"
SIM_ARGS="${SIM_ARGS:-}"
TRACE_ARGS="${TRACE_ARGS:-}"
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
    "$VENV_PYTHON" trace_gen.py --out-dir "$TRACE_DIR" $TRACE_ARGS
fi

shopt -s nullglob
traces=("$TRACE_DIR"/*.bin)
if (( ${#traces[@]} == 0 )); then
    if (( run_traces )); then
        echo "Error: trace_gen.py ran but wrote no traces to $TRACE_DIR." >&2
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

echo "==> Simulating ${#traces[@]} traces x cache sizes [$CACHE_SIZES]"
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
for size in $CACHE_SIZES; do
    for trace in "${traces[@]}"; do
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
    report_flags=(--results "$RESULTS"
                  --meta "CACHE_SIZES=$CACHE_SIZES" --meta "SIM_ARGS=$SIM_ARGS")
    # With --skip-traces, the TRACE_ARGS that made the traces aren't known.
    if (( run_traces )); then
        report_flags+=(--meta "TRACE_ARGS=$TRACE_ARGS")
    else
        report_flags+=(--meta "TRACE_ARGS=(reused existing traces)")
    fi
    [[ -n "$REPORT_LABEL" ]] && report_flags+=(--label "$REPORT_LABEL")
    "$VENV_PYTHON" report.py "${report_flags[@]}"
fi
