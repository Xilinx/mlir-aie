# Copyright (C) 2023 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %PYTHON %s | FileCheck %s

from aie.dialects.aiex import *
from aie.dialects.aie import (
    device,
    AIEDevice,
    object_fifo,
    tile,
)
from util import construct_and_print_module


# CHECK-LABEL: runtimeSeq
# CHECK: aie.runtime_sequence @sequence0()
# CHECK: aie.runtime_sequence @seq1()
@construct_and_print_module
def runtimeSeq():
    @device(AIEDevice.npu1)
    def device_body():
        @runtime_sequence()
        def sequence0():
            npu_write32(0xFFFF, 0xEEEE)

        @runtime_sequence(sym_name="seq1")
        def sequence1():
            npu_write32(0x1111, 0x2222)


# CHECK-LABEL: v8bfp16ebs8Binding
# CHECK: !aie.objectfifo<memref<256x!aiex.bfp<"v8bfp16ebs8">>>
@construct_and_print_module
def v8bfp16ebs8Binding():
    @device(AIEDevice.npu2)
    def device_body():
        P = tile(0, 0)
        C = tile(1, 2)

        object_fifo(
            "dummy", P, C, 1, datatype=np.ndarray[(256,), np.dtype[v8bfp16ebs8]]
        )


# CHECK-LABEL: v16bfp16ebs16Binding
# CHECK: !aie.objectfifo<memref<256x!aiex.bfp<"v16bfp16ebs16">>>
@construct_and_print_module
def v16bfp16ebs16Binding():
    @device(AIEDevice.npu2)
    def device_body():
        P = tile(0, 0)
        C = tile(1, 2)

        object_fifo(
            "dummy", P, C, 1, datatype=np.ndarray[(256,), np.dtype[v16bfp16ebs16]]
        )
