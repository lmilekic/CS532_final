import csv

import pandas as pd

from mlcache.report import main


SIMULATOR_FIELDS = (
    "trace", "cache_size", "line_size", "associativity", "num_sets", "policy",
    "flush_at_end", "total_requests", "request_hits", "request_misses",
    "line_accesses", "split_accesses", "read_hits", "write_hits", "read_misses",
    "write_misses", "line_hit_rate", "compulsory_misses", "conflict_misses",
    "capacity_misses", "clean_evictions", "dirty_evictions", "flushed_dirty_lines",
    "dram_bytes_read", "dram_bytes_written", "total_cycles", "memory_stall_cycles",
    "hit_latency_cycles", "miss_penalty_cycles", "dram_bandwidth_bytes_per_cycle",
    "split_tensor_buffers", "weight_ways", "bypass_output", "bypassed_bytes",
    "bypass_misses", "stride_prefetch_enabled", "prefetch_distance",
    "prefetches_issued", "prefetches_useful", "prefetch_late_uses",
    "prefetch_lateness_cycles", "prefetch_accuracy", "prefetch_coverage",
    "prefetch_timeliness_cycles",
)


def test_report_preserves_all_simulator_csv_fields(tmp_path):
    results_path = tmp_path / "results.csv"
    row = dict.fromkeys(SIMULATOR_FIELDS, 0)
    row.update({
        "trace": "conv_4_valid_1x1_fp32.bin",
        "cache_size": 512,
        "line_size": 64,
        "associativity": 8,
        "num_sets": 1,
        "policy": "LRU",
        "total_requests": 2,
        "request_hits": 1,
        "request_misses": 1,
        "line_accesses": 2,
        "read_hits": 1,
        "read_misses": 1,
        "line_hit_rate": 0.5,
        "compulsory_misses": 1,
        "dram_bytes_read": 64,
        "total_cycles": 102,
        "memory_stall_cycles": 100,
        "hit_latency_cycles": 1,
        "miss_penalty_cycles": 100,
        "dram_bandwidth_bytes_per_cycle": 16,
        "prefetch_distance": 1,
    })
    pd.DataFrame([row], columns=SIMULATOR_FIELDS).to_csv(results_path, index=False)
    raw_results = results_path.read_bytes()

    main([
        "--results", str(results_path),
        "--reports-dir", str(tmp_path / "reports"),
        "--no-compare",
    ])

    report_dir = next((tmp_path / "reports").iterdir())
    with (report_dir / "metrics.csv").open(newline="") as metrics_file:
        metrics_fields = set(next(csv.reader(metrics_file)))
    assert set(SIMULATOR_FIELDS) - {"trace"} <= metrics_fields
    assert "trace_name" in metrics_fields
    assert (report_dir / "results.csv").read_bytes() == raw_results
