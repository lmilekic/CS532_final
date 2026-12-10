"""2D convolution kernels and Stage 1 trace generators.

The single-channel baseline and multi-channel reference use valid CNN-style
cross-correlation (stride 1, no padding). Trace records use the same format as
trace_gen.py and can be passed directly to the Stage 2 simulator.
"""

import argparse
import os
from numbers import Integral
from pathlib import Path

import numpy as np

from .trace_gen import (
    ACTIVATION,
    BASE_A,
    BASE_B,
    BASE_C,
    CORE_ID,
    ELEMENT_SIZES,
    OUTPUT,
    READ,
    WEIGHT,
    WRITE,
    get_access_info,
    write_access,
)


def convolution2d(input_matrix, kernel):
    """Return a float32 valid CNN-style cross-correlation of two 2D arrays."""
    input_matrix = np.asarray(input_matrix)
    kernel = np.asarray(kernel)
    if input_matrix.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Input and kernel must both be 2D")

    height, width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape
    if kernel_height == 0 or kernel_width == 0:
        raise ValueError("Kernel dimensions must be positive")
    if kernel_height > height or kernel_width > width:
        raise ValueError("Kernel must fit within the input")

    output = np.zeros(
        (height - kernel_height + 1, width - kernel_width + 1),
        dtype=np.float32,
    )
    for out_y in range(output.shape[0]):
        for out_x in range(output.shape[1]):
            accumulator = np.float32(0)
            for kernel_y in range(kernel_height):
                for kernel_x in range(kernel_width):
                    accumulator += (
                        np.float32(input_matrix[out_y + kernel_y, out_x + kernel_x])
                        * np.float32(kernel[kernel_y, kernel_x])
                    )
            output[out_y, out_x] = accumulator
    return output


def convolution2d_multichannel(input_tensor, weights, layout="nchw"):
    """Return a float32 valid cross-correlation for one image and OIHW weights.

    The input shape is (Cin, H, W) for NCHW or (H, W, Cin) for NHWC.
    Weights always use OIHW shape (Cout, Cin, Kh, Kw). The returned output
    follows the input layout: (Cout, Hout, Wout) or (Hout, Wout, Cout).
    """
    input_tensor = np.asarray(input_tensor)
    weights = np.asarray(weights)
    if input_tensor.ndim != 3 or weights.ndim != 4:
        raise ValueError("Input must be 3D and weights must be 4D")
    if layout not in ("nchw", "nhwc"):
        raise ValueError("Unsupported activation layout")

    if layout == "nchw":
        input_channels, height, width = input_tensor.shape
    else:
        height, width, input_channels = input_tensor.shape
    output_channels, weight_input_channels, kernel_height, kernel_width = weights.shape
    if min(input_channels, output_channels, height, width, kernel_height, kernel_width) <= 0:
        raise ValueError("Tensor dimensions must be positive")
    if input_channels != weight_input_channels:
        raise ValueError("Input and weight channel counts must match")
    if kernel_height > height or kernel_width > width:
        raise ValueError("Kernel must fit within the input")

    output_height = height - kernel_height + 1
    output_width = width - kernel_width + 1
    if layout == "nchw":
        output = np.zeros((output_channels, output_height, output_width), dtype=np.float32)
    else:
        output = np.zeros((output_height, output_width, output_channels), dtype=np.float32)

    for output_channel in range(output_channels):
        for output_y in range(output_height):
            for output_x in range(output_width):
                accumulator = np.float32(0)
                for input_channel in range(input_channels):
                    for kernel_y in range(kernel_height):
                        for kernel_x in range(kernel_width):
                            if layout == "nchw":
                                input_value = input_tensor[
                                    input_channel, output_y + kernel_y, output_x + kernel_x
                                ]
                            else:
                                input_value = input_tensor[
                                    output_y + kernel_y, output_x + kernel_x, input_channel
                                ]
                            accumulator += (
                                np.float32(input_value)
                                * np.float32(
                                    weights[output_channel, input_channel, kernel_y, kernel_x]
                                )
                            )

                if layout == "nchw":
                    output[output_channel, output_y, output_x] = accumulator
                else:
                    output[output_y, output_x, output_channel] = accumulator
    return output


def convolution_trace_filename(input_size, kernel_size=3, precision="fp32"):
    """Return the filename for a square valid-convolution trace."""
    return f"conv_{input_size}_valid_{kernel_size}x{kernel_size}_{precision}.bin"


def multichannel_convolution_trace_filename(
    height, width, input_channels, output_channels,
    kernel_height, kernel_width, layout="nchw", precision="fp32",
):
    """Return a filename that identifies a multi-channel convolution workload."""
    return (
        f"conv_h{height}_w{width}_cin{input_channels}_cout{output_channels}_"
        f"k{kernel_height}x{kernel_width}_{layout}_{precision}.bin"
    )


def _element_address(base, index, precision):
    if precision == "int4":
        return base + index // 2, 1
    size = int(ELEMENT_SIZES[precision])
    return base + index * size, size


def _storage_bytes(elements, precision):
    if precision == "int4":
        return (elements + 1) // 2
    return elements * int(ELEMENT_SIZES[precision])


def generate_multichannel_convolution_trace(
    height,
    width,
    input_channels,
    output_channels,
    kernel_height,
    kernel_width,
    filename,
    layout="nchw",
    precision="fp32",
    max_trace_bytes=1024**3,
):
    """Write a multi-channel convolution trace using a fixed logical loop order.

    Traversal is output-channel, output-y, output-x, input-channel, kernel-y,
    kernel-x for both activation layouts. Weights remain OIHW. Each multiply-
    accumulate emits activation and weight reads; each output emits one FP32
    write after accumulation. Precision controls input/weight trace storage,
    not the arithmetic in the numerical reference kernel.
    """
    dimensions = (
        height, width, input_channels, output_channels, kernel_height, kernel_width,
    )
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value <= 0
           for value in dimensions):
        raise ValueError("Input, channel, and filter dimensions must be positive integers")
    height, width, input_channels, output_channels, kernel_height, kernel_width = (
        int(value) for value in dimensions
    )
    if layout not in ("nchw", "nhwc"):
        raise ValueError("Unsupported activation layout")
    if precision not in ELEMENT_SIZES:
        raise ValueError(f"Unsupported precision format: {precision}")
    if kernel_height > height or kernel_width > width:
        raise ValueError("Kernel must fit within the input")
    if max_trace_bytes is not None and max_trace_bytes < 0:
        raise ValueError("max_trace_bytes must be non-negative or None")

    output_height = height - kernel_height + 1
    output_width = width - kernel_width + 1
    output_elements = output_height * output_width * output_channels
    multiply_accumulates = (
        output_elements * input_channels * kernel_height * kernel_width
    )
    total_accesses = 2 * multiply_accumulates + output_elements
    expected_trace_bytes = total_accesses * 16
    if max_trace_bytes is not None and expected_trace_bytes > max_trace_bytes:
        raise ValueError(
            f"Trace requires approximately {expected_trace_bytes / 1024**3:.2f} GB, "
            "exceeding the configured trace limit."
        )

    input_storage_bytes = _storage_bytes(
        input_channels * height * width, precision
    )
    weight_storage_bytes = _storage_bytes(
        output_channels * input_channels * kernel_height * kernel_width, precision
    )
    output_storage_bytes = output_elements * 4
    if (BASE_A + input_storage_bytes > BASE_B
            or BASE_B + weight_storage_bytes > BASE_C
            or BASE_C + output_storage_bytes > 2**64):
        raise ValueError("Tensor address regions overlap or exceed the 64-bit address space")

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    input_reads = 0
    weight_reads = 0
    output_writes = 0
    try:
        with open(tmp, "wb") as trace:
            for output_channel in range(output_channels):
                for output_y in range(output_height):
                    for output_x in range(output_width):
                        for input_channel in range(input_channels):
                            for kernel_y in range(kernel_height):
                                for kernel_x in range(kernel_width):
                                    if layout == "nchw":
                                        input_index = (
                                            (input_channel * height + output_y + kernel_y) * width
                                            + output_x + kernel_x
                                        )
                                    else:
                                        input_index = (
                                            ((output_y + kernel_y) * width + output_x + kernel_x)
                                            * input_channels + input_channel
                                        )
                                    weight_index = (
                                        ((output_channel * input_channels + input_channel)
                                         * kernel_height + kernel_y)
                                        * kernel_width + kernel_x
                                    )
                                    input_address, input_size = _element_address(
                                        BASE_A, input_index, precision
                                    )
                                    weight_address, weight_size = _element_address(
                                        BASE_B, weight_index, precision
                                    )
                                    write_access(
                                        trace, READ, CORE_ID, input_size, ACTIVATION, input_address
                                    )
                                    write_access(
                                        trace, READ, CORE_ID, weight_size, WEIGHT, weight_address
                                    )
                                    input_reads += 1
                                    weight_reads += 1

                        if layout == "nchw":
                            output_index = (
                                (output_channel * output_height + output_y) * output_width
                                + output_x
                            )
                        else:
                            output_index = (
                                (output_y * output_width + output_x) * output_channels
                                + output_channel
                            )
                        write_access(
                            trace, WRITE, CORE_ID, 4, OUTPUT, BASE_C + output_index * 4
                        )
                        output_writes += 1
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

    return {
        "height": height,
        "width": width,
        "input_channels": input_channels,
        "output_channels": output_channels,
        "kernel_height": kernel_height,
        "kernel_width": kernel_width,
        "output_height": output_height,
        "output_width": output_width,
        "layout": layout,
        "precision": precision,
        "multiply_accumulates": multiply_accumulates,
        "output_elements": output_elements,
        "input_reads": input_reads,
        "weight_reads": weight_reads,
        "output_writes": output_writes,
        "total_accesses": total_accesses,
        "trace_bytes": expected_trace_bytes,
        "input_storage_bytes": input_storage_bytes,
        "weight_storage_bytes": weight_storage_bytes,
        "output_storage_bytes": output_storage_bytes,
    }


def multichannel_trace_configs():
    """Return the curated Stage 1 channel and layout comparison workloads."""
    base = {
        "height": 32,
        "width": 32,
        "kernel_height": 3,
        "kernel_width": 3,
        "precision": "fp32",
    }
    return [
        {**base, "input_channels": 4, "output_channels": 1, "layout": "nchw"},
        {**base, "input_channels": 8, "output_channels": 1, "layout": "nchw"},
        {**base, "input_channels": 4, "output_channels": 4, "layout": "nchw"},
        {**base, "input_channels": 4, "output_channels": 4, "layout": "nhwc"},
    ]


def generate_multichannel_traces(out_dir="output/traces"):
    """Generate the curated multi-channel traces used by the Stage 1 experiments."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for config in multichannel_trace_configs():
        filename = multichannel_convolution_trace_filename(**config)
        stats = generate_multichannel_convolution_trace(
            **config,
            filename=out_dir / filename,
        )
        rows.append({
            "File": filename,
            "Matrix Size": stats["height"],
            "Order": "convolution",
            "Input Height": stats["height"],
            "Input Width": stats["width"],
            "Input Channels": stats["input_channels"],
            "Output Channels": stats["output_channels"],
            "Filter Height": stats["kernel_height"],
            "Filter Width": stats["kernel_width"],
            "Filter Size": f"{stats['kernel_height']}x{stats['kernel_width']}",
            "Layout": stats["layout"],
            "Precision": stats["precision"],
            "Tile Size": None,
            "MACs": stats["multiply_accumulates"],
            "Output Elements": stats["output_elements"],
            "Input Reads": stats["input_reads"],
            "Filter Reads": stats["weight_reads"],
            "Output Writes": stats["output_writes"],
            "Accesses": stats["total_accesses"],
            "Trace Size (Bytes)": stats["trace_bytes"],
            "File Size (MB)": round(stats["trace_bytes"] / 1024**2, 2),
        })
    return rows


def generate_convolution_trace(
    height,
    width,
    kernel_height,
    kernel_width,
    filename,
    precision="fp32",
    max_trace_bytes=1024**3,
):
    """Write a valid-convolution trace and return its access counts.

    Input and filter elements are read for each multiply-accumulate. Each output
    value is accumulated in a register and written once as FP32.
    """
    if min(height, width, kernel_height, kernel_width) <= 0:
        raise ValueError("Input and kernel dimensions must be positive")
    if kernel_height > height or kernel_width > width:
        raise ValueError("Kernel must fit within the input")
    if precision not in ELEMENT_SIZES:
        raise ValueError(f"Unsupported precision format: {precision}")

    output_height = height - kernel_height + 1
    output_width = width - kernel_width + 1
    output_elements = output_height * output_width
    multiply_accumulates = output_elements * kernel_height * kernel_width
    expected_trace_bytes = (2 * multiply_accumulates + output_elements) * 16
    if max_trace_bytes is not None and expected_trace_bytes > max_trace_bytes:
        raise ValueError(
            f"Trace requires approximately {expected_trace_bytes / 1024**3:.2f} GB, "
            "exceeding the configured trace limit."
        )

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    input_shape = (height, width)
    filter_shape = (kernel_height, kernel_width)
    counts = {"input_reads": 0, "filter_reads": 0, "output_writes": 0}
    try:
        with open(tmp, "wb") as trace:
            for out_y in range(output_height):
                for out_x in range(output_width):
                    for kernel_y in range(kernel_height):
                        for kernel_x in range(kernel_width):
                            input_address, input_size, _ = get_access_info(
                                out_y + kernel_y,
                                out_x + kernel_x,
                                *input_shape,
                                BASE_A,
                                precision,
                                "row_major",
                                1,
                            )
                            filter_address, filter_size, _ = get_access_info(
                                kernel_y,
                                kernel_x,
                                *filter_shape,
                                BASE_B,
                                precision,
                                "row_major",
                                1,
                            )
                            write_access(
                                trace, READ, CORE_ID, input_size, ACTIVATION, input_address
                            )
                            write_access(
                                trace, READ, CORE_ID, filter_size, WEIGHT, filter_address
                            )
                            counts["input_reads"] += 1
                            counts["filter_reads"] += 1

                    output_index = out_y * output_width + out_x
                    write_access(
                        trace, WRITE, CORE_ID, 4, OUTPUT, BASE_C + output_index * 4
                    )
                    counts["output_writes"] += 1
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

    counts["total_accesses"] = sum(counts.values())
    counts["trace_bytes"] = counts["total_accesses"] * 16
    return counts


def generate_all(out_dir="output/traces", matrix_sizes=(32,), kernel_size=3, precision="fp32"):
    """Generate one square-input convolution trace per supported matrix size."""
    out_dir = Path(out_dir)
    rows = []
    for size in matrix_sizes:
        if size < kernel_size:
            continue
        filename = convolution_trace_filename(size, kernel_size, precision)
        stats = generate_convolution_trace(
            size,
            size,
            kernel_size,
            kernel_size,
            out_dir / filename,
            precision=precision,
        )
        rows.append({
            "File": filename,
            "Matrix Size": size,
            "Order": "convolution",
            "Input Height": size,
            "Input Width": size,
            "Input Channels": 1,
            "Output Channels": 1,
            "Filter Height": kernel_size,
            "Filter Width": kernel_size,
            "Filter Size": f"{kernel_size}x{kernel_size}",
            "Layout": "nchw",
            "Precision": precision,
            "Tile Size": None,
            "MACs": stats["input_reads"],
            "Output Elements": stats["output_writes"],
            "Input Reads": stats["input_reads"],
            "Filter Reads": stats["filter_reads"],
            "Output Writes": stats["output_writes"],
            "Accesses": stats["total_accesses"],
            "Trace Size (Bytes)": stats["trace_bytes"],
            "File Size (MB)": round(stats["trace_bytes"] / 1024**2, 2),
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default="output/traces",
                        help="directory to write traces to (default: output/traces)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32],
                        help="square input sizes to export (default: 32)")
    parser.add_argument("--kernel-size", type=int, default=3,
                        help="square filter dimension (default: 3)")
    parser.add_argument("--precision", choices=ELEMENT_SIZES, default="fp32",
                        help="input and filter precision (default: fp32)")
    args = parser.parse_args(argv)
    if args.kernel_size <= 0:
        parser.error("--kernel-size must be positive")
    if any(size <= 0 for size in args.sizes):
        parser.error("--sizes must be positive")

    rows = generate_all(args.out_dir, args.sizes, args.kernel_size, args.precision)
    for row in rows:
        print(f"{row['File']:<40} {row['Accesses']:>10,} accesses")
    print(f"Wrote {len(rows)} convolution traces to {args.out_dir}")


if __name__ == "__main__":
    main()
