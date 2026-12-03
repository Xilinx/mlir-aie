//===- resource_stages_object_past_one_bd.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A core consumer's object of 16384 words is past one core BD's length, so
// the split moves it as a chain of two BDs and the placers plan both. It does
// not fit the core's memory, which aie-resource-stages reports, as it does
// for an object one BD holds.

// RUN: not aie-opt --pass-pipeline='builtin.module(aie-resource-stages{placer=sequential_placer})' %s 2>&1 | FileCheck %s
// RUN: not aie-opt --pass-pipeline='builtin.module(aie-resource-stages)' %s 2>&1 | FileCheck %s

// CHECK: error: 'aie.buffer' op could not be placed: buffer "in__cons__buf0" needs 65536 bytes and this tile has no room left for it

module {
  aie.device(npu2) {
    %core = aie.logical_tile<CoreTile>(?, ?)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16384xf32>>
    %c = aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<16384xf32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<16384xf32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%arg0 : memref<16384xf32> offset = 0 len = 16384 sizes = [1, 1, 1, 16384] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
