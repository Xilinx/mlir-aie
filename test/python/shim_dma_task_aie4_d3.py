# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# Five shim BD entries where the shim BDs have a d3 (AIE4) are [iteration, d3,
# d2, d1, d0]: the BD length covers d0..d3 and only the first entry repeats.
from aie.dialects.aie import *
from aie.dialects.aie import BdIteration
from aie.dialects.aiex import (
    npu_dma_memcpy_nd,
    runtime_sequence,
    shim_dma_single_bd_task,
)
from aie.extras.context import mlir_mod_ctx
from aie.helpers.taplib import TensorAccessPattern
from aie.passmanager import PassManager


def build_task(
    dev,
    use_tap=False,
    sizes=None,
    strides=None,
    expected_length=48,
    expected_repeat=0,
    expected_sizes=None,
    expected_strides=None,
):
    sizes = [1, 2, 2, 3, 4] if sizes is None else sizes
    strides = [0, 30, 12, 4, 1] if strides is None else strides
    expected_sizes = sizes if expected_sizes is None else expected_sizes
    expected_strides = strides if expected_strides is None else expected_strides
    with mlir_mod_ctx() as ctx:

        @device(dev)
        def body():
            shim = tile(0, 0)
            shim_dma_allocation("input", shim, DMAChannelDir.MM2S, 0)

            @runtime_sequence(T.memref(256, T.i32()))
            def sequence(arg):
                if use_tap:
                    tap = TensorAccessPattern((256,), 0, sizes, strides)
                    shim_dma_single_bd_task("input", arg, tap=tap)
                else:
                    shim_dma_single_bd_task("input", arg, sizes=sizes, strides=strides)

        assert ctx.module.operation.verify()
        sequence_op = next(
            op
            for op in ctx.module.body.operations[0].body_region.blocks[0].operations
            if isinstance(op, RuntimeSequenceOp)
        )
        task = sequence_op.body.blocks[0].operations[0]
        dma_bd_op = task.body.blocks[0].operations[0]
        assert list(dma_bd_op.static_sizes) == expected_sizes
        assert list(dma_bd_op.static_strides) == expected_strides
        assert dma_bd_op.static_len.value == expected_length
        assert task.repeat_count.value == expected_repeat
        print(dma_bd_op)
        if dev != AIEDevice.npu3:
            return
        PassManager.parse(
            "builtin.module(aie.device(aie-normalize-dma-bd-dims,"
            "aie-substitute-shim-dma-allocations,"
            "aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu))"
        ).run(ctx.module.operation)
        assert ctx.module.operation.verify()
        writebd = sequence_op.body.blocks[0].operations[0]
        print(writebd)


# CHECK: len = 48 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]
# CHECK: aiex.npu.writebd
# CHECK-SAME: buffer_length = 48 : i32
# CHECK-SAME: d2_size = 2 : i32
# CHECK-SAME: d3_size = 2 : i32, d3_stride = 30 : i32
build_task(AIEDevice.npu3)

# A tap is coalesced first. This one merges into two dimensions, which need no
# d3: four entries, as without one.
# CHECK: len = 48 sizes = [1, 1, 2, 24] strides = [0, 0, 30, 1]
# CHECK: aiex.npu.writebd
# CHECK-SAME: buffer_length = 48 : i32
build_task(
    AIEDevice.npu3,
    use_tap=True,
    expected_sizes=[1, 1, 2, 24],
    expected_strides=[0, 0, 30, 1],
)

# A tap that still has five dimensions once coalesced keeps a d3.
# CHECK: len = 48 sizes = [2, 2, 2, 3, 4] strides = [100, 40, 17, 5, 1]
# CHECK: aiex.npu.writebd
# CHECK-SAME: d3_size = 2 : i32, d3_stride = 40 : i32
build_task(
    AIEDevice.npu3,
    use_tap=True,
    sizes=[2, 2, 2, 3, 4],
    strides=[100, 40, 17, 5, 1],
    expected_repeat=1,
)

# The iteration stays apart from the four addressing dimensions.
# CHECK: len = 48 sizes = [2, 2, 2, 3, 4] strides = [60, 30, 12, 4, 1]
# CHECK: aiex.npu.writebd
# CHECK-SAME: d3_size = 2 : i32, d3_stride = 30 : i32
# CHECK-SAME: iteration_size = 1 : i32, iteration_stride = 60 : i32
build_task(
    AIEDevice.npu3, sizes=[2, 2, 2, 3, 4], strides=[60, 30, 12, 4, 1], expected_repeat=1
)

# Without a shim d3 every entry before the last three iterates.
# CHECK: len = 24 sizes = [1, 2, 2, 3, 4] strides = [0, 30, 12, 4, 1]
build_task(AIEDevice.npu2, expected_length=24, expected_repeat=1)


def build_memcpy(dev, tap):
    with mlir_mod_ctx() as ctx:

        @device(dev)
        def body():
            shim = tile(0, 0)
            shim_dma_allocation("input", shim, DMAChannelDir.MM2S, 0)

            @runtime_sequence(T.memref(256, T.i32()))
            def sequence(arg):
                npu_dma_memcpy_nd("input", 0, arg, tap=tap)

        assert ctx.module.operation.verify()
        print(ctx.module)


# A five-dimension access pattern that does not coalesce gives a five-entry
# dma_memcpy_nd.
# CHECK-LABEL: aie.device(npu3)
# CHECK: aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0, 8][2, 2, 2, 3, 4][100, 40, 17, 5, 1])
build_memcpy(
    AIEDevice.npu3,
    TensorAccessPattern((256,), 8, [2, 2, 2, 3, 4], [100, 40, 17, 5, 1]),
)

# A four-dimension one keeps four entries.
# CHECK-LABEL: aie.device(npu3)
# CHECK: aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][2, 2, 3, 4][30, 12, 4, 1])
build_memcpy(
    AIEDevice.npu3, TensorAccessPattern((256,), 0, [2, 2, 3, 4], [30, 12, 4, 1])
)

# A unit innermost dimension coalesces away, leaving four entries and the
# flat offset at d0, whose stride is 1.
# CHECK-LABEL: aie.device(npu3)
# CHECK: aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 3][2, 2, 2, 4][64, 24, 8, 1])
build_memcpy(
    AIEDevice.npu3, TensorAccessPattern((256,), 3, [2, 2, 2, 4, 1], [64, 24, 8, 1, 0])
)


def build_memcpy_lists(dev, **kwargs):
    with mlir_mod_ctx() as ctx:

        @device(dev)
        def body():
            shim = tile(0, 0)
            shim_dma_allocation("input", shim, DMAChannelDir.MM2S, 0)

            @runtime_sequence(T.memref(256, T.i32()))
            def sequence(arg):
                npu_dma_memcpy_nd("input", 0, arg, **kwargs)

        assert ctx.module.operation.verify()
        print(ctx.module)


# Five sizes default to five zero offsets, and to five strides.
# CHECK-LABEL: aie.device(npu3)
# CHECK: aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0, 0][2, 2, 2, 3, 4][60, 30, 12, 4, 1])
build_memcpy_lists(AIEDevice.npu3, sizes=[2, 2, 2, 3, 4], strides=[60, 30, 12, 4, 1])
# CHECK-LABEL: aie.device(npu3)
# CHECK: aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0, 0][2, 1, 1, 1, 8][0, 0, 0, 0, 1])
build_memcpy_lists(AIEDevice.npu3, sizes=[2, 1, 1, 1, 8])


def build_iteration_task():
    with mlir_mod_ctx() as ctx:

        @device(AIEDevice.npu3)
        def body():
            shim = tile(0, 0)
            shim_dma_allocation("input", shim, DMAChannelDir.MM2S, 0)

            @runtime_sequence(T.memref(256, T.i32()))
            def sequence(arg):
                shim_dma_single_bd_task(
                    "input",
                    arg,
                    sizes=[2, 2, 3, 4],
                    strides=[40, 16, 4, 1],
                    iteration=BdIteration(size=2, stride=100),
                )

        assert ctx.module.operation.verify()
        print(ctx.module)
        PassManager.parse(
            "builtin.module(aie.device(aie-normalize-dma-bd-dims,"
            "aie-substitute-shim-dma-allocations,"
            "aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu))"
        ).run(ctx.module.operation)
        assert ctx.module.operation.verify()
        print(ctx.module)


# Beside the iteration attribute, four entries are d3..d0 and the length
# covers them.
# CHECK: aie.dma_bd({{.*}} len = 48 sizes = [2, 2, 3, 4] strides = [40, 16, 4, 1])
# CHECK-SAME: iteration = #aie.bd_iteration<size = 2, stride = 100, current = 0>
# CHECK: aiex.npu.writebd
# CHECK-SAME: buffer_length = 48 : i32
# CHECK-SAME: d3_size = 2 : i32, d3_stride = 40 : i32
# CHECK-SAME: iteration_size = 1 : i32, iteration_stride = 100 : i32
build_iteration_task()
