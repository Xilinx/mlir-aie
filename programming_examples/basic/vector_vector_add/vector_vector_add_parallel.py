import argparse
import time

import aie.iron as iron
import numpy as np
from aie.iron import CompileTime, In, Out
from aie.iron.algorithms import transform_parallel_binary
from aie.utils.verify import assert_pass


@iron.jit(aiecc_flags=["--dump-intermediates"])
def vector_vector_add_parallel(
    input0: In,
    input1: In,
    output: Out,
    *,
    num_elements: CompileTime[int],
    dtype: CompileTime[type],
    tile_size: CompileTime[int] = 16,
):
    tensor_ty = np.ndarray[(num_elements,), np.dtype[dtype]]

    return transform_parallel_binary(
        lambda a, b: a + b,
        tensor_ty,
        tile_size=tile_size,
        num_channels=1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num-elements", type=int, default=16512)
    parser.add_argument("-i", "--iters", type=int, default=10)
    args = parser.parse_args()

    if args.iters <= 0:
        raise ValueError("Number of iterations must be positive.")

    num_columns = iron.get_current_device().cols
    required_multiple = 16 * num_columns

    if args.num_elements % required_multiple != 0:
        raise ValueError(
            f"Vector size must be divisible by {required_multiple} "
            f"(tile_size=16 × columns={num_columns})."
        )

    input0 = iron.randint(
        0, 100, (args.num_elements,), dtype=np.int32, device="npu"
    )
    input1 = iron.randint(
        0, 100, (args.num_elements,), dtype=np.int32, device="npu"
    )
    output = iron.zeros_like(input0)

    print(f"Vector size: {args.num_elements:,}")
    print(f"NPU columns: {iron.get_current_device().cols}")
    print("Workers per column: 1")

    # Compile and warm up
    vector_vector_add_parallel(
        input0,
        input1,
        output,
        num_elements=args.num_elements,
        dtype=input0.dtype,
    )

    # Benchmark NPU
    start = time.perf_counter()

    for _ in range(args.iters):
        vector_vector_add_parallel(
            input0,
            input1,
            output,
            num_elements=args.num_elements,
            dtype=input0.dtype,
        )

    npu_time = (time.perf_counter() - start) / args.iters

    # Benchmark CPU
    a_cpu = input0.numpy()
    b_cpu = input1.numpy()

    start = time.perf_counter()

    cpu_output = None

    for _ in range(args.iters):
        cpu_output = a_cpu + b_cpu

    cpu_time = (time.perf_counter() - start) / args.iters

    print(f"NPU average: {npu_time * 1000:.3f} ms")
    print(f"CPU average: {cpu_time * 1000:.3f} ms")

    assert_pass(
        cpu_output,
        output.numpy(),
        fail_msg="Parallel vector addition mismatch",
    )


if __name__ == "__main__":
    main()
