from mlcache.sweep import ensure_traces, expand_jobs, sim_flags
from mlcache.sweep_experiments import EXPERIMENTS


def test_stage_two_feature_experiments_cover_behavioral_controls():
    assert {"split_buffers", "output_bypass", "flush", "timing"} <= set(EXPERIMENTS)

    split_settings = EXPERIMENTS["split_buffers"].hw(128)
    assert [setting.get("weight_ways") for setting in split_settings[1:]] == [2, 4, 6]

    timing_settings = EXPERIMENTS["timing"].hw(128)
    assert {setting["hw_change"] for setting in timing_settings} == {
        "baseline", "hit latency 2", "hit latency 4", "miss penalty 50",
        "miss penalty 200", "DRAM bandwidth 8", "DRAM bandwidth 32",
    }


def test_sim_flags_preserve_baseline_and_express_feature_overrides():
    base = {
        "size": 32768, "line": 64, "assoc": 8, "policy": "lru", "prefetch": 0,
    }
    assert "--flush" in sim_flags(base)
    assert "--csv" in sim_flags(base)

    split = sim_flags({**base, "split_buffers": True, "weight_ways": 4, "flush": False})
    assert split[split.index("--weight-ways") + 1] == "4"
    assert "--split-buffers" in split
    assert "--flush" not in split

    bypass = sim_flags({**base, "bypass_output": True})
    assert "--bypass-output" in bypass


def test_feature_experiments_expand_for_gemm_and_convolution():
    rows, skipped = expand_jobs(
        ["split_buffers", "output_bypass", "flush", "timing"],
        [128],
        "traces",
    )
    assert not skipped
    assert {row["experiment"] for row in rows} == {
        "split_buffers", "output_bypass", "flush", "timing",
    }
    trace_names = {row["trace"].name for row in rows}
    assert "gemm_128_ijk_row_major_fp32.bin" in trace_names
    assert "gemm_128_tiled_tile16.bin" in trace_names
    assert "conv_h32_w32_cin4_cout4_k3x3_nchw_fp32.bin" in trace_names
    assert "conv_h32_w32_cin4_cout4_k3x3_nhwc_fp32.bin" in trace_names


def test_hardware_sweeps_include_both_convolution_layouts():
    for experiment in ("line_size", "assoc_policy", "prefetch"):
        rows, skipped = expand_jobs([experiment], [128], "traces")
        trace_names = {row["trace"].name for row in rows}
        assert not skipped
        assert "conv_h32_w32_cin4_cout4_k3x3_nchw_fp32.bin" in trace_names
        assert "conv_h32_w32_cin4_cout4_k3x3_nhwc_fp32.bin" in trace_names


def test_trace_generation_supports_single_job_mode(tmp_path):
    trace = tmp_path / "gemm_2_ijk_row_major_fp32.bin"
    ensure_traces(
        [{"trace": trace, "n": 2, "spec": {}}],
        tmp_path,
        jobs=1,
    )
    assert trace.is_file()
