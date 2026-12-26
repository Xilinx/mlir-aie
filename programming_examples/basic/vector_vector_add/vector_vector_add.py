# vector_vector_add/vector_vector_add.py -*- Python -*-
#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Element-wise vector + vector add — IRON API design with ``@iron.jit``.

The design body delegates to ``aie.iron.algorithms.transform_binary``,
which handles the ObjectFifo / Worker / Runtime plumbing for any binary
element-wise lambda.
"""

import argparse
import time

import aie.iron as iron
import numpy as np
from aie.iron import CompileTime, In, Out
from aie.iron.algorithms import transform_binary
from aie.utils.verify import assert_pass


@iron.jit
def vector_vector_add(
    input0: In,
    input1: In,
    output: Out,
    *,
    num_elements: CompileTime[int],
    dtype: CompileTime[type],
    tile_size: CompileTime[int] = 16,
):
    tensor_ty = np.ndarray[(num_elements,), np.dtype[dtype]]
    return transform_binary(lambda a, b: a + b, tensor_ty, tile_size=tile_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-n", "--num-elements", type=int, default=32)
    args = parser.parse_args()

    input0 = iron.randint(0, 100, (args.num_elements,), dtype=np.int32, device="npu")
    input1 = iron.randint(0, 100, (args.num_elements,), dtype=np.int32, device="npu")
    output = iron.zeros_like(input0)

    if input0.shape != input1.shape or input0.shape != output.shape:
        raise ValueError("All three tensors must share the same shape.")
    if input0.dtype != input1.dtype or input0.dtype != output.dtype:
        raise ValueError("All three tensors must share the same dtype.")
    if len(input0.shape) != 1:
        raise ValueError("Function only supports vectors.")

    num_elements = int(np.size(input0))

    # Compile and warm up
    vector_vector_add(
        input0,
        input1,
        output,
        num_elements=num_elements,
        dtype=input0.dtype,
    )

    repeats = 100

    # NPU benchmark
    start = time.perf_counter()

    for _ in range(repeats):
        vector_vector_add(
            input0,
            input1,
            output,
            num_elements=num_elements,
            dtype=input0.dtype,
        )

    npu_time = (time.perf_counter() - start) / repeats

    # CPU benchmark
    a_cpu = input0.numpy()
    b_cpu = input1.numpy()

    start = time.perf_counter()

    for _ in range(repeats):
        cpu_output = a_cpu + b_cpu

    cpu_time = (time.perf_counter() - start) / repeats

    print(f"Vector size: {num_elements:,} elements")
    print(f"NPU average: {npu_time * 1000:.3f} ms")
    print(f"CPU average: {cpu_time * 1000:.3f} ms")

    if args.verbose:
        print(f"{'input0':>4} + {'input1':>4} = {'output':>4}")
        print("-" * 34)

        for idx, (a, b, c) in enumerate(
            zip(input0[:10], input1[:10], output[:10])
        ):
            print(f"{idx:2}: {a:4} + {b:4} = {c:4}")

    # Verify NPU output against CPU reference
    assert_pass(
        cpu_output,
        output.numpy(),
        fail_msg="vector_vector_add output mismatch",
    )


if __name__ == "__main__":
    main()
