import numpy as np
import pandas as pd
import pytest

from mlcache.conv_kernel import (
    convolution2d,
    convolution2d_multichannel,
    generate_convolution_trace,
    generate_multichannel_convolution_trace,
    multichannel_convolution_trace_filename,
)
from mlcache.report import add_metrics, parse_trace
from mlcache.trace_gen import (
    ACTIVATION,
    BASE_A,
    BASE_B,
    BASE_C,
    OUTPUT,
    READ,
    WEIGHT,
    WRITE,
    generate_all,
    read_trace,
    validate_trace,
)


def test_convolution2d_computes_valid_output():
    input_matrix = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    kernel = np.array([[1, 0], [0, -1]], dtype=np.float32)

    result = convolution2d(input_matrix, kernel)

    np.testing.assert_array_equal(result, [[-4, -4], [-4, -4]])


def test_convolution2d_rejects_kernel_larger_than_input():
    with pytest.raises(ValueError, match="fit within the input"):
        convolution2d(np.ones((2, 2)), np.ones((3, 1)))


def test_convolution_trace_has_expected_records_and_addresses(tmp_path):
    trace_path = tmp_path / "conv.bin"

    stats = generate_convolution_trace(4, 5, 2, 3, trace_path)
    records = read_trace(trace_path)

    assert stats["input_reads"] == 54
    assert stats["filter_reads"] == 54
    assert stats["output_writes"] == 9
    assert stats["total_accesses"] == 117
    assert trace_path.stat().st_size == 117 * 16
    assert validate_trace(trace_path) == 117
    assert records[0] == (BASE_A, READ, 0, 4, ACTIVATION)
    assert records[1] == (BASE_B, READ, 0, 4, WEIGHT)
    assert records[-1][1] == WRITE
    assert records[-1][4] == OUTPUT


def test_report_parses_convolution_and_uses_convolution_flops():
    assert parse_trace("conv_8_valid_3x3_fp32.bin") == {
        "trace_name": "conv_8_valid_3x3_fp32.bin",
        "matrix_size": 8,
        "input_height": 8,
        "input_width": 8,
        "input_channels": 1,
        "output_channels": 1,
        "order": "convolution",
        "layout": "nchw",
        "precision": "fp32",
        "tile": 0,
        "workload": "convolution",
        "kernel_height": 3,
        "kernel_width": 3,
    }

    row = {
        "trace": "conv_8_valid_3x3_fp32.bin",
        "line_accesses": 1,
        "read_hits": 0,
        "write_hits": 0,
        "request_hits": 0,
        "total_requests": 1,
        "read_misses": 1,
        "write_misses": 0,
        "compulsory_misses": 1,
        "conflict_misses": 0,
        "capacity_misses": 0,
        "line_size": 64,
        "dram_bytes_read": 64,
        "dram_bytes_written": 0,
        "total_cycles": 1,
        "memory_stall_cycles": 0,
        "stride_prefetch_enabled": False,
        "prefetches_issued": 0,
        "prefetch_accuracy": 0,
        "prefetch_coverage": 0,
        "prefetch_timeliness_cycles": 0,
        "prefetches_useful": 0,
    }
    metrics = add_metrics(pd.DataFrame([row]))

    assert metrics.loc[0, "flops"] == 2 * 6 * 6 * 3 * 3
    assert metrics.loc[0, "label"] == "conv valid 3x3 fp32"


def test_stage1_export_includes_visualized_filter_sizes(tmp_path):
    rows = generate_all(tmp_path, matrix_sizes=(5,))
    convolution_rows = [row for row in rows if row["Order"] == "convolution"]
    convolution_files = {row["File"] for row in convolution_rows}

    assert convolution_files == {
        "conv_5_valid_1x1_fp32.bin",
        "conv_5_valid_3x3_fp32.bin",
        "conv_5_valid_5x5_fp32.bin",
    }
    for row in convolution_rows:
        assert row["Input Reads"] == row["Filter Reads"]
        assert row["Accesses"] == (
            row["Input Reads"] + row["Filter Reads"] + row["Output Writes"]
        )
        assert row["Trace Size (Bytes)"] == row["Accesses"] * 16
        assert validate_trace(tmp_path / row["File"]) == row["Accesses"]


def test_stage1_can_scale_gemm_without_scaling_convolution(tmp_path):
    rows = generate_all(
        tmp_path, matrix_sizes=(2, 3), convolution_sizes=(3,)
    )
    gemm_sizes = {
        row["Matrix Size"] for row in rows if row["Order"] != "convolution"
    }
    convolution_sizes = {
        row["Matrix Size"] for row in rows if row["Order"] == "convolution"
    }

    assert gemm_sizes == {2, 3}
    assert convolution_sizes == {3}


def test_multichannel_convolution_matches_independent_reference_in_both_layouts():
    rng = np.random.default_rng(42)
    input_nchw = rng.normal(size=(2, 4, 5)).astype(np.float32)
    weights = rng.normal(size=(3, 2, 2, 3)).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(
        input_nchw, (2, 3), axis=(1, 2)
    )
    expected = np.einsum("cyxrs,ocrs->oyx", windows, weights, dtype=np.float32)

    nchw_result = convolution2d_multichannel(input_nchw, weights, layout="nchw")
    nhwc_result = convolution2d_multichannel(
        input_nchw.transpose(1, 2, 0), weights, layout="nhwc"
    )

    assert nchw_result.shape == (3, 3, 3)
    assert nhwc_result.shape == (3, 3, 3)
    np.testing.assert_allclose(nchw_result, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        nhwc_result.transpose(2, 0, 1), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize(
    ("precision", "size", "weight_channel_offset"),
    [("fp32", 4, 24), ("fp16", 2, 12), ("int8", 1, 6), ("int4", 1, 3)],
)
def test_multichannel_trace_counts_and_layout_addresses(
    tmp_path, layout, precision, size, weight_channel_offset
):
    trace_path = tmp_path / multichannel_convolution_trace_filename(
        4, 5, 2, 2, 2, 3, layout, precision
    )
    stats = generate_multichannel_convolution_trace(
        4, 5, 2, 2, 2, 3, trace_path, layout=layout, precision=precision
    )
    records = read_trace(trace_path)

    assert stats["output_height"] == 3
    assert stats["output_width"] == 3
    assert stats["output_elements"] == 18
    assert stats["multiply_accumulates"] == 216
    assert stats["input_reads"] == stats["weight_reads"] == 216
    assert stats["output_writes"] == 18
    assert stats["total_accesses"] == 450
    assert stats["trace_bytes"] == trace_path.stat().st_size == 450 * 16
    assert validate_trace(trace_path) == 450

    channel_one_input_index = 20 if layout == "nchw" else 1
    next_x_input_index = 1 if layout == "nchw" else 2
    assert records[0] == (BASE_A, READ, 0, size, ACTIVATION)
    assert records[2] == (
        BASE_A + (
            next_x_input_index // 2
            if precision == "int4"
            else next_x_input_index * size
        ),
        READ,
        0,
        size,
        ACTIVATION,
    )
    assert records[12] == (
        BASE_A + (channel_one_input_index // 2 if precision == "int4"
                 else channel_one_input_index * size),
        READ,
        0,
        size,
        ACTIVATION,
    )
    assert records[13] == (
        BASE_B + weight_channel_offset,
        READ,
        0,
        size,
        WEIGHT,
    )
    assert records[24] == (BASE_C, WRITE, 0, 4, OUTPUT)
    assert all(record[3] == 4 for record in records if record[4] == OUTPUT)


def test_multichannel_trace_rejects_mismatched_channels_and_invalid_layout(tmp_path):
    with pytest.raises(ValueError, match="Unsupported activation layout"):
        generate_multichannel_convolution_trace(
            4, 4, 1, 1, 3, 3, tmp_path / "bad-layout.bin", layout="row_major"
        )

    with pytest.raises(ValueError, match="positive integers"):
        generate_multichannel_convolution_trace(
            4, 4, 0, 1, 3, 3, tmp_path / "bad-channels.bin"
        )


def test_report_parses_multichannel_layout_and_flops():
    name = "conv_h32_w32_cin4_cout4_k3x3_nhwc_fp32.bin"
    parsed = parse_trace(name)
    assert parsed["input_height"] == parsed["input_width"] == 32
    assert parsed["input_channels"] == parsed["output_channels"] == 4
    assert parsed["layout"] == "nhwc"

    row = {
        "trace": name,
        "line_accesses": 1,
        "read_hits": 0,
        "write_hits": 0,
        "request_hits": 0,
        "total_requests": 1,
        "read_misses": 1,
        "write_misses": 0,
        "compulsory_misses": 1,
        "conflict_misses": 0,
        "capacity_misses": 0,
        "line_size": 64,
        "dram_bytes_read": 64,
        "dram_bytes_written": 0,
        "total_cycles": 1,
        "memory_stall_cycles": 0,
        "stride_prefetch_enabled": False,
        "prefetches_issued": 0,
        "prefetch_accuracy": 0,
        "prefetch_coverage": 0,
        "prefetch_timeliness_cycles": 0,
        "prefetches_useful": 0,
    }
    metrics = add_metrics(pd.DataFrame([row]))
    assert metrics.loc[0, "flops"] == 2 * 30 * 30 * 4 * 4 * 3 * 3
    assert metrics.loc[0, "label"] == "conv Cin=4 Cout=4 3x3 nhwc fp32"


def test_combined_export_includes_curated_multichannel_traces(tmp_path):
    rows = generate_all(tmp_path, matrix_sizes=(32,))
    multi_rows = [
        row for row in rows
        if row["Order"] == "convolution" and row["Input Channels"] > 1
    ]
    configs = {
        (row["Input Channels"], row["Output Channels"], row["Layout"])
        for row in multi_rows
    }

    assert configs == {
        (4, 1, "nchw"),
        (8, 1, "nchw"),
        (4, 4, "nchw"),
        (4, 4, "nhwc"),
    }
    for row in multi_rows:
        assert row["MACs"] == (
            30 * 30 * row["Input Channels"] * row["Output Channels"] * 9
        )
        assert row["Accesses"] == 2 * row["MACs"] + row["Output Writes"]
        assert row["Trace Size (Bytes)"] == row["Accesses"] * 16
        assert validate_trace(tmp_path / row["File"]) == row["Accesses"]
        assert parse_trace(row["File"])["layout"] == row["Layout"]
