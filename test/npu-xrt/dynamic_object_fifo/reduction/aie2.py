#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# REQUIRES: ryzen_ai_npu1, peano
#
# RUN: %PEANO_INSTALL_DIR/bin/clang++ --target=aie2-none-unknown-elf -O2 \
# RUN:   -std=c++20 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ \
# RUN:   -I%S/../../../../include -I%S/../../../../third_party/aie_api/include \
# RUN:   -c %S/kernel.cc -o ./kernel.o
# RUN: %python %S/aie2.py > ./aie2.mlir
# RUN: %aiecc --get-npu-insts --get-xclbin --xclbin-name=final.xclbin --npu-insts-name=insts.bin ./aie2.mlir
# RUN: %host_clang %S/test.cpp -o test.exe -std=c++17 -Wall %xrt_flags %host_link_flags %test_utils_flags
# RUN: %run_on_npu1% ./test.exe
import numpy as np

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.iron.controlflow import forever_, range_
from aie.extras.context import mlir_mod_ctx

N = 100
O = 50
n_rows = 10
dev = AIEDevice.npu1_1col
col = 0


def reduction():
    with mlir_mod_ctx() as ctx:

        @device(dev)
        def device_body():
            tile_ty = np.ndarray[(N // n_rows,), np.dtype[np.int32]]

            # Tile declarations
            ShimTile = tile(col, 0)
            ComputeTile = tile(col, 2)

            # AIE-array data movement with object fifos
            of_in = object_fifo("in", ShimTile, ComputeTile, [2, 4], tile_ty)
            of_out = object_fifo("out", ComputeTile, ShimTile, 2, tile_ty)

            # AIE Core Function declarations
            add_10_i32 = external_func(
                "add_10_i32", inputs=[tile_ty, tile_ty, tile_ty], link_with="kernel.o"
            )

            # Set up compute tiles
            @core(ComputeTile)
            def core_body():
                for _ in forever_():
                    elemOut = of_out.acquire(ObjectFifoPort.Produce, 1)
                    elemsIn = of_in.acquire(ObjectFifoPort.Consume, 2)
                    add_10_i32(elemsIn[0], elemsIn[1], elemOut)
                    of_in.release(ObjectFifoPort.Consume, 2)
                    of_out.release(ObjectFifoPort.Produce, 1)

            # To/from AIE-array data movement
            tensor_in_ty = np.ndarray[(N,), np.dtype[np.int32]]
            tensor_out_ty = np.ndarray[(O,), np.dtype[np.int32]]

            @runtime_sequence(tensor_in_ty, tensor_out_ty)
            def sequence(A, C):
                in_task = shim_dma_single_bd_task(
                    of_in, A, sizes=[1, 1, 1, N], issue_token=True
                )
                out_task = shim_dma_single_bd_task(
                    of_out, C, sizes=[1, 1, 1, O], issue_token=True
                )
                dma_start_task(in_task, out_task)
                dma_await_task(in_task, out_task)

    print(ctx.module)


reduction()
