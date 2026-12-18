//===- decompose_large_dma_unit_d3.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A five-entry dma_memcpy_nd whose d3 has size one verifies and decomposes as
// its four-entry form, with the d3 offset moved into d0's.
//
// RUN: aie-opt --aie-decompose-large-dma-bd %s | FileCheck %s

// CHECK-LABEL: @unit_d3
// CHECK:         aiex.npu.dma_memcpy_nd(%{{.*}}[0, 0, 0, 16384][1, 2, 2048, 2][0, 8192, 4, 1])
module @unit_d3 {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @in(%shim, MM2S, 0)
    aie.runtime_sequence(%a: memref<32768xi32>) {
      aiex.npu.dma_memcpy_nd(%a[0, 1, 0, 0, 0][1, 1, 1, 4096, 2][0, 16384, 0, 4, 1]) {id = 0 : i64, metadata = @in} : memref<32768xi32>
    }
  }
}
