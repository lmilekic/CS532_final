"""Parameter sweep: run the experiments in sweep_experiments.py through the cache simulator.

Each run writes output/sweeps/<timestamp>[_label]/ with results.csv (one row per experiment,
trace and hardware setting), run_info.json, and the analysis (figures/ and summary.md).
Traces are shared between sweeps in output/sweeps/traces/ and regenerated when trace_gen.py
changes.

Usage:
    python -m mlcache.sweep                              # all experiments, 64×64 matrices
    python -m mlcache.sweep --sizes 64 128 --label writeup
    python -m mlcache.sweep --experiments sw_vs_hw prefetch
    python -m mlcache.sweep --list                       # list the experiments
    python -m mlcache.sweep --analyze output/sweeps/<dir>  # redo the analysis only
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import conv_kernel, trace_gen
from .report import git_info
from .sweep_experiments import BASELINE_HW, EXPERIMENTS, baseline_cache, traces_for

ROOT = Path(__file__).resolve().parent.parent
TRACE_GEN = Path(__file__).resolve().with_name("trace_gen.py")
CONV_TRACE_GEN = Path(__file__).resolve().with_name("conv_kernel.py")


def trace_filename(n, spec):
    if spec.get("trace_kind") == "multichannel_conv":
        config = {key: value for key, value in spec.items() if key != "trace_kind"}
        return conv_kernel.multichannel_convolution_trace_filename(**config)
    return trace_gen.trace_filename(n, **spec)


def valid_geometry(size, line, assoc):
    """True if the simulator accepts this cache geometry (power-of-two line and set count)."""
    if line <= 0 or assoc <= 0 or line & (line - 1):
        return False
    if size % (line * assoc):
        return False
    sets = size // (line * assoc)
    return sets > 0 and not sets & (sets - 1)


def sim_flags(settings):
    """Simulator options for one hardware setting."""
    flags = ["--size", str(settings["size"]), "--line", str(settings["line"]),
             "--assoc", str(settings["assoc"]), "--policy", settings["policy"],
             "--hit-latency", str(settings.get("hit_latency", 1)),
             "--miss-penalty", str(settings.get("miss_penalty", 100)),
             "--dram-bandwidth", str(settings.get("dram_bandwidth", 16))]
    if settings["prefetch"]:
        flags += ["--prefetch-distance", str(settings["prefetch"])]
    if settings.get("split_buffers", False):
        flags += ["--split-buffers"]
        if settings.get("weight_ways") is not None:
            flags += ["--weight-ways", str(settings["weight_ways"])]
    if settings.get("bypass_output", False):
        flags += ["--bypass-output"]
    if settings.get("flush", True):
        flags.append("--flush")
    return flags + ["--csv"]


def expand_jobs(names, sizes, trace_dir):
    """Expand experiments into result rows; returns (rows, skipped) for invalid cache geometries."""
    rows, skipped = [], []
    for name in names:
        exp = EXPERIMENTS[name]
        for n in sizes:
            specs = traces_for(exp, n)
            for override in exp.hw(n):
                override = dict(override)
                hw_change = override.pop("hw_change", "")
                settings = {**BASELINE_HW, "size": baseline_cache(n), **override}
                for spec in specs:
                    row = {"experiment": name, "n": n, "hw_change": hw_change, "spec": spec,
                           "trace": Path(trace_dir) / trace_filename(n, spec),
                           "settings": settings}
                    if valid_geometry(settings["size"], settings["line"], settings["assoc"]):
                        rows.append(row)
                    else:
                        skipped.append({**row, "reason": "invalid cache geometry"})
    return rows, skipped


def _generate(args):
    n, spec, trace_dir = args
    if spec.get("trace_kind") == "multichannel_conv":
        config = {key: value for key, value in spec.items() if key != "trace_kind"}
        return conv_kernel.generate_multichannel_convolution_trace(
            **config,
            filename=Path(trace_dir) / trace_filename(n, spec),
        )
    return trace_gen.generate_trace(n, spec, trace_dir)


def ensure_traces(rows, trace_dir, jobs=None):
    """Generate traces that are missing or older than trace_gen.py; return how many were made."""
    Path(trace_dir).mkdir(parents=True, exist_ok=True)
    needed = {}
    for row in rows:
        path = row["trace"]
        source = CONV_TRACE_GEN if row["spec"].get("trace_kind") == "multichannel_conv" else TRACE_GEN
        gen_mtime = source.stat().st_mtime
        if path not in needed and (not path.exists() or path.stat().st_mtime < gen_mtime):
            needed[path] = (row["n"], row["spec"], trace_dir)
    if not needed:
        return 0
    print(f"==> Generating {len(needed)} traces in {trace_dir}")
    if len(needed) == 1 or jobs == 1:
        for args in needed.values():
            _generate(args)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(_generate, needed.values()))
    return len(needed)


def find_simulator_or_none():
    build = Path(os.environ.get("BUILD", "build"))
    if not build.is_absolute():
        build = ROOT / build
    for name in ("cache_sim.exe", "cache_sim"):
        if (build / name).is_file():
            return build / name
    return None


def find_simulator():
    sim = find_simulator_or_none()
    if sim is None:
        raise SystemExit("error: cache_sim not found. Build it with 'make'.")
    return sim


def build_simulator():
    make = os.environ.get("MAKE") or shutil.which("make") or shutil.which("mingw32-make")
    if not make:
        raise SystemExit("error: GNU make was not found. Install make or mingw32-make.")
    subprocess.run([make, "--no-print-directory", "all"], cwd=ROOT, check=True)


def run_simulator(sim, trace, settings):
    """Run one simulation; return its CSV row as a dict (header order preserved)."""
    flags = sim_flags(settings)
    proc = subprocess.run([str(sim), "--trace", str(trace), *flags], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"error: simulator failed on {trace} with {' '.join(flags)}:\n{proc.stderr.strip()}")
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    if len(rows) != 1:
        raise SystemExit(f"error: unexpected simulator output for {trace}:\n{proc.stdout}")
    return rows[0]


def _sweep_dir(out_root, label):
    name = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if label:
        name += "_" + re.sub(r"[^A-Za-z0-9._-]+", "-", label)
    out, i = out_root / name, 2
    while out.exists():
        out, i = out_root / f"{name}-{i}", i + 1
    return out


def run_sweep(names, sizes, out_root=Path("output/sweeps"), label=None, jobs=None, build=True):
    """Run the named experiments at the given matrix sizes; return the sweep directory."""
    start = time.monotonic()
    out_root = Path(out_root)
    trace_dir = out_root / "traces"
    rows, skipped = expand_jobs(names, sizes, trace_dir)
    counts = {}
    for s in skipped:  # one warning per experiment and setting, not per trace
        st = s["settings"]
        k = (s["experiment"], s["n"], st["size"], st["line"], st["assoc"], s["reason"])
        counts[k] = counts.get(k, 0) + 1
    for (exp, n, size, line, assoc, reason), count in counts.items():
        print(f"warning: {exp}: skipping {size} B / {line} B lines / {assoc}-way at {n}×{n} "
              f"({reason}; {count} runs)", file=sys.stderr)
    if not rows:
        raise SystemExit("error: no valid simulator runs for these experiments and sizes.")
    generated = ensure_traces(rows, trace_dir, jobs)
    if build:
        build_simulator()
    sim = find_simulator()

    def key(row):
        return str(row["trace"]), tuple(sorted(row["settings"].items()))

    unique = {key(r): r for r in rows}
    print(f"==> Running {len(unique)} simulations for {len(rows)} result rows")
    with ThreadPoolExecutor(max_workers=jobs or os.cpu_count()) as pool:
        futures = {k: pool.submit(run_simulator, sim, r["trace"], r["settings"]) for k, r in unique.items()}
        results = {k: f.result() for k, f in futures.items()}  # re-raises a failed run's SystemExit

    out = _sweep_dir(out_root, label)
    out.mkdir(parents=True)
    sim_cols = list(next(iter(results.values())))
    tmp = out / "results.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "n", "hw_change", *sim_cols])
        writer.writeheader()
        for r in rows:
            writer.writerow({"experiment": r["experiment"], "n": r["n"], "hw_change": r["hw_change"],
                             **results[key(r)]})
    tmp.replace(out / "results.csv")

    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git_info(),
        "sizes": sizes,
        "experiments": {name: EXPERIMENTS[name].question for name in names},
        "baseline_hw": {**BASELINE_HW, "size": "2·n² bytes"},
        "jobs_run": len(unique),
        "rows": len(rows),
        "skipped": [{"experiment": s["experiment"], "n": s["n"], "trace": s["trace"].name,
                     "settings": s["settings"], "reason": s["reason"]} for s in skipped],
        "traces_generated": generated,
        "seconds": round(time.monotonic() - start, 1),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"==> Sweep written to {out}/ ({len(rows)} rows, {len(unique)} simulations, "
          f"{len(skipped)} skipped, {info['seconds']} s)")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiments", nargs="+", metavar="NAME", default=list(EXPERIMENTS),
                        help="experiments to run (default: all; see --list)")
    parser.add_argument("--sizes", nargs="+", type=int, default=[64], metavar="N",
                        help="square matrix sizes (default: 64)")
    parser.add_argument("--label", help="suffix for the sweep directory name")
    parser.add_argument("--jobs", type=int, default=None, help="parallel jobs (default: CPU count)")
    parser.add_argument("--out-root", default="output/sweeps", help="where sweeps go (default: %(default)s)")
    parser.add_argument("--list", action="store_true", help="list the experiments and exit")
    parser.add_argument("--analyze", metavar="DIR", help="only rerun the analysis of an existing sweep")
    parser.add_argument("--no-analyze", action="store_true", help="skip the analysis step")
    parser.add_argument("--peak-flops", type=float, default=16.0, metavar="F",
                        help="assumed compute peak in FLOPs/cycle for the roofline (default: %(default)s)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # × and · in messages; Windows pipes default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if args.list:
        for name, exp in EXPERIMENTS.items():
            print(f"{name:<16} {exp.question}")
        return
    unknown = [n for n in args.experiments if n not in EXPERIMENTS]
    if unknown:
        parser.error(f"unknown experiment(s) {', '.join(unknown)}; choose from {', '.join(EXPERIMENTS)}")
    if any(n <= 0 for n in args.sizes):
        parser.error("--sizes must be positive")

    if args.analyze:
        from .sweep_analysis import analyze
        print(f"Summary written to {analyze(Path(args.analyze), args.peak_flops)}")
        return
    out = run_sweep(args.experiments, args.sizes, Path(args.out_root), args.label, args.jobs)
    if args.no_analyze:
        return
    try:
        from .sweep_analysis import analyze
    except ImportError:
        print("note: sweep_analysis.py not available; skipping the analysis", file=sys.stderr)
        return
    print(f"Summary written to {analyze(out, args.peak_flops)}")


if __name__ == "__main__":
    main()
