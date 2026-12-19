#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# REQUIRES: ryzen_ai_npu1, peano
#
# RUN: %PEANO_INSTALL_DIR/bin/clang++ --target=aie2-none-unknown-elf -O2 \
# RUN:   -std=c++20 -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ \
# RUN:   -I%S/../../../include -I%S/../../../third_party/aie_api/include \
# RUN:   -c %S/kernel.cc -o ./kernel.o
# RUN: %python %S/aie2.py > ./aie2.mlir
# RUN: %aiecc --get-npu-insts --get-xclbin --xclbin-name=final.xclbin --npu-insts-name=insts.bin ./aie2.mlir
# RUN: %host_clang %S/test.cpp -o test.exe -std=c++17 -Wall %xrt_flags %host_link_flags %test_utils_flags
# RUN: %run_on_npu1% ./test.exe
import numpy as np
from aie.extras.context import mlir_mod_ctx

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.iron.controlflow import range_

dtype = np.int16
a_len = 8
b_len = 12
c_offset = 2
c_len = a_len + b_len


def design():

    with mlir_mod_ctx() as ctx:

        @device(AIEDevice.npu1)
        def device_body():
            a_ty = np.ndarray[(a_len,), np.dtype[dtype]]
            b_ty = np.ndarray[(b_len,), np.dtype[dtype]]
            c_ty = np.ndarray[(c_len,), np.dtype[dtype]]

            concat_func = external_func(
                "concat",
                inputs=[a_ty, b_ty, c_ty, np.int32, np.int32, np.int32],
                link_with="kernel.o",
            )

            # Tile declarations as tile[row][col]
            tiles = [[tile(col, row) for col in range(0, 4)] for row in range(0, 6)]
            # Shim tiles: tiles[0][0..3]
            # Mem tiles: tiles[1][0..3]
            # Cores: tiles[2..5][0..3]

            fifo_a = object_fifo("fifo_a", tiles[0][0], tiles[2][0], 2, a_ty)
            fifo_b = object_fifo("fifo_b", tiles[0][0], tiles[2][0], 2, b_ty)
            fifo_c = object_fifo("fifo_c", tiles[2][0], tiles[0][0], 2, c_ty)

            # Core
            @core(tiles[2][0])
            def core_body():
                for _ in range_(0, 0xFFFFFFFF):
                    elem_c = fifo_c.acquire(ObjectFifoPort.Produce, 1)
                    elem_a = fifo_a.acquire(ObjectFifoPort.Consume, 1)
                    elem_b = fifo_b.acquire(ObjectFifoPort.Consume, 1)
                    concat_func(
                        elem_a,
                        elem_b,
                        elem_c,
                        a_len,
                        b_len,
                        c_len,
                    )
                    fifo_a.release(ObjectFifoPort.Consume, 1)
                    fifo_b.release(ObjectFifoPort.Consume, 1)
                    fifo_c.release(ObjectFifoPort.Produce, 1)

            # To/from AIE-array data movement
            @runtime_sequence(a_ty, b_ty, c_ty)
            def sequence(A, B, C):
                a_task = shim_dma_single_bd_task(
                    fifo_a,
                    A,
                    offset=0,
                    sizes=[1, a_len // 4, 2, 2],
                    strides=[0, 2, a_len // 2, 1],
                )
                b_task = shim_dma_single_bd_task(
                    fifo_b,
                    B,
                    offset=0,
                    sizes=[1, 2, b_len // 4, 2],
                    strides=[0, 2, 4, 1],
                )
                c_task = shim_dma_single_bd_task(
                    fifo_c,
                    C,
                    offset=c_offset,
                    sizes=[1, 1, 1, c_len],
                    strides=[0, 0, 0, 1],
                    issue_token=True,
                )
                dma_start_task(a_task, b_task, c_task)
                dma_free_task(a_task, b_task)
                dma_await_task(c_task)

    print(ctx.module)


design()
