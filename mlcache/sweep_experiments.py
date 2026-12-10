"""Experiment definitions for the parameter sweep (sweep.py).

Each experiment answers one question from the project proposal. It names the traces it
needs (generate_memory_trace options) and the hardware settings it varies; every setting it
doesn't vary stays at the baseline below. To add an experiment, add an entry to EXPERIMENTS
and a figure function to sweep_analysis.FIGURES.

Hardware settings include cache geometry, policy, prefetch distance, tensor-way partitioning,
output bypass, flush behavior, and timing overrides. An optional "hw_change" key labels a
setting in comparisons.
"""

import sys
from dataclasses import dataclass
from itertools import product
from typing import Callable

from .trace_gen import LOOP_ORDERS, MEMORY_LAYOUTS, PRECISIONS

# Baseline hardware; the cache size depends on the matrix size (baseline_cache).
BASELINE_HW = {
    "line": 64, "assoc": 8, "policy": "lru", "prefetch": 0,
    "flush": True, "split_buffers": False, "bypass_output": False,
    "hit_latency": 1, "miss_penalty": 100, "dram_bandwidth": 16,
}
TILES = [4, 8, 16, 32]
LINES = [16, 32, 64, 128]


def cache_sizes(n):
    """Powers of two from n²/2 to 8·n² bytes; the fp32 footprint of A, B and C is 12·n²."""
    sizes, size = [], n * n // 2
    while size <= 8 * n * n:
        sizes.append(size)
        size *= 2
    return sizes


def baseline_cache(n):
    """Cache size for experiments that hold capacity fixed: 2·n² bytes, about 1/6 of the footprint."""
    return 2 * n * n


def grid(**axes):
    """Cartesian product of the given setting lists, as override dicts."""
    keys = list(axes)
    return [dict(zip(keys, values)) for values in product(*axes.values())]


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    traces: Callable[[int], list]  # n -> list of trace specs
    hw: Callable[[int], list]      # n -> list of overrides merged over the baseline hardware


def traces_for(exp, n):
    """exp.traces(n) without tiled specs whose tile is larger than the matrix."""
    specs = []
    for spec in exp.traces(n):
        if spec.get("tiled") and spec["tile_size"] > n:
            print(f"warning: {exp.name}: skipping tile {spec['tile_size']} for {n}×{n} matrices",
                  file=sys.stderr)
            continue
        specs.append(spec)
    return specs


# --- Trace specs ----------------------------------------------------------------

def naive():
    return {}


def order(o, layout="row_major"):
    return {"order": o, "layout": layout}


def tiled(t, layout="row_major", precision="fp32"):
    return {"tiled": True, "tile_size": t, "layout": layout, "precision": precision}


def all_sw_variants(n):
    return ([order(o) for o in LOOP_ORDERS]
            + [order("ijk", layout) for layout in MEMORY_LAYOUTS if layout != "row_major"]
            + [{"precision": p} for p in PRECISIONS if p != "fp32"]
            + [tiled(t) for t in TILES]
            + [tiled(16, layout=layout) for layout in ("col_major", "blocked")]
            + [tiled(16, precision=p) for p in ("fp16", "int8", "int4")])


def sw_vs_hw_changes(n):
    changes = [("baseline", {}), ("2× cache", {"size": 2 * baseline_cache(n)}),
               ("4× cache", {"size": 4 * baseline_cache(n)}), ("2× assoc", {"assoc": 16}),
               ("2× line", {"line": 128}), ("prefetch d=2", {"prefetch": 2})]
    return [{"hw_change": label, **override} for label, override in changes]


def feature_traces(n):
    return [
        naive(),
        tiled(16),
        *multichannel_conv_traces(),
    ]


def multichannel_conv_traces():
    return [
        {
            "trace_kind": "multichannel_conv",
            "height": 32,
            "width": 32,
            "input_channels": 4,
            "output_channels": 4,
            "kernel_height": 3,
            "kernel_width": 3,
            "layout": layout,
            "precision": "fp32",
        }
        for layout in ("nchw", "nhwc")
    ]


def timing_changes(n):
    changes = [("baseline", {})]
    changes += [(f"hit latency {value}", {"hit_latency": value}) for value in (2, 4)]
    changes += [(f"miss penalty {value}", {"miss_penalty": value}) for value in (50, 200)]
    changes += [(f"DRAM bandwidth {value}", {"dram_bandwidth": value}) for value in (8, 32)]
    return [{"hw_change": label, **override} for label, override in changes]


EXPERIMENTS = {e.name: e for e in [
    Experiment(
        "sw_vs_cache",
        "How does each software choice's DRAM traffic scale with capacity? "
        "Where does extra capacity stop helping?",
        all_sw_variants,
        lambda n: grid(size=cache_sizes(n))),
    Experiment(
        "tile_vs_cache",
        "Where does tiling hit diminishing returns, and how does the best tile size depend on capacity?",
        lambda n: [naive()] + [tiled(t) for t in TILES],
        lambda n: grid(size=cache_sizes(n))),
    Experiment(
        "line_size",
        "How does line size trade spatial locality against cache pollution for each access pattern?",
        lambda n: [naive(), order("ikj"), tiled(16), *multichannel_conv_traces()],
        lambda n: grid(line=LINES, size=cache_sizes(n))),
    Experiment(
        "assoc_policy",
        "How many conflict misses does associativity remove, and does the replacement policy "
        "matter once associativity is 4 or more?",
        lambda n: [naive(), tiled(16), order("ijk", "col_major"), *multichannel_conv_traces()],
        lambda n: grid(assoc=[1, 2, 4, 8, 16], policy=["lru", "fifo", "random"])),
    Experiment(
        "prefetch",
        "How accurate, complete and timely is the stride prefetcher for each access pattern, "
        "and where does it help versus waste bandwidth?",
        lambda n: [order(o) for o in LOOP_ORDERS] + [tiled(16), *multichannel_conv_traces()],
        lambda n: grid(prefetch=[0, 1, 2, 4], size=cache_sizes(n))),
    Experiment(
        "layout_order",
        "How do data layout and loop order interact?",
        lambda n: [order(o, layout) for o in LOOP_ORDERS for layout in MEMORY_LAYOUTS],
        lambda n: [{}]),
    Experiment(
        "precision_line",
        "Does narrower data interact with line size?",
        lambda n: [{"precision": p} for p in PRECISIONS],
        lambda n: grid(line=LINES)),
    Experiment(
        "sw_vs_hw",
        "Which single change, software or hardware, buys the most DRAM-traffic and stall reduction, "
        "and which software and hardware pair is best?",
        lambda n: [naive(), order("ikj"), order("ijk", "blocked"), {"precision": "int8"},
                   {"precision": "int4"}, tiled(16)],
        sw_vs_hw_changes),
    Experiment(
        "split_buffers",
        "How does reserving cache ways for weights affect traffic and stalls?",
        feature_traces,
        lambda n: [{"hw_change": "shared cache"},
                   *[{"hw_change": f"{ways} weight ways", "split_buffers": True, "weight_ways": ways}
                     for ways in (2, 4, 6)]]),
    Experiment(
        "output_bypass",
        "Does bypassing output writes reduce cache pollution, traffic, or stalls?",
        feature_traces,
        lambda n: [{"hw_change": "output cached"},
                   {"hw_change": "output bypassed", "bypass_output": True}]),
    Experiment(
        "flush",
        "How much traffic and modeled time comes from flushing dirty lines at the end?",
        feature_traces,
        lambda n: [{"hw_change": "no final flush", "flush": False},
                   {"hw_change": "final flush", "flush": True}]),
    Experiment(
        "timing",
        "How sensitive are modeled cycles to hit latency, DRAM miss penalty, and bandwidth?",
        feature_traces,
        timing_changes),
]}
