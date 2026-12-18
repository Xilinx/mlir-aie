//===- good-14.mlir --------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-buffer-addresses --aie-dma-tasks-to-npu %s | FileCheck %s

// A memtile BD has a d3 on AIE2 and AIE2P too: five entries are [iteration,
// d3, d2, d1, d0]. d0..d3 cover the BD length, 4 * 2 * 2 * 3 = 48 elements,
// and the iteration stays separate. Steps are encoded less one; the iteration
// size is encoded as 5 - 1.

// CHECK-LABEL: aie.device(npu1)
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 48 : i32
// CHECK-SAME: d0_size = 4 : i32
// CHECK-SAME: d1_size = 2 : i32, d1_stride = 3 : i32
// CHECK-SAME: d2_size = 2 : i32, d2_stride = 7 : i32
// CHECK-SAME: d3_size = 3 : i32, d3_stride = 15 : i32
// CHECK-SAME: iteration_size = 4 : i32, iteration_stride = 47 : i32
module {
  aie.device(npu1) {
    %tile_0_1 = aie.tile(0, 1)
    %buf0 = aie.buffer(%tile_0_1) : memref<240xi32>

    aie.runtime_sequence() {
      %t0 = aiex.dma_configure_task(%tile_0_1, MM2S, 0) {
          aie.dma_bd(%buf0 : memref<240xi32> offset = 0 len = 48 sizes = [5, 3, 2, 2, 4] strides = [48, 16, 8, 4, 1]) {bd_id = 0 : i32}
          aie.end
      }
    }
  }
}

// -----

// The iteration attribute with four entries is the same BD.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 48 : i32
// CHECK-SAME: d0_size = 4 : i32
// CHECK-SAME: d1_size = 2 : i32, d1_stride = 3 : i32
// CHECK-SAME: d2_size = 2 : i32, d2_stride = 7 : i32
// CHECK-SAME: d3_size = 3 : i32, d3_stride = 15 : i32
// CHECK-SAME: iteration_size = 4 : i32, iteration_stride = 47 : i32
module {
  aie.device(npu2) {
    %tile_0_1 = aie.tile(0, 1)
    %buf0 = aie.buffer(%tile_0_1) : memref<240xi32>

    aie.runtime_sequence() {
      %t0 = aiex.dma_configure_task(%tile_0_1, MM2S, 0) {
          aie.dma_bd(%buf0 : memref<240xi32> offset = 0 len = 48 sizes = [3, 2, 2, 4] strides = [16, 8, 4, 1]) {bd_id = 0 : i32, iteration = #aie.bd_iteration<size = 5, stride = 48, current = 0>}
          aie.end
      }
    }
  }
}

// -----

// Four entries keep [iteration, d2, d1, d0]: no d3, and D2_Wrap is not written.

// CHECK-LABEL: aie.device(npu1)
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 16 : i32
// CHECK-NOT: d3_size
// CHECK-SAME: iteration_size = 2 : i32, iteration_stride = 15 : i32
module {
  aie.device(npu1) {
    %tile_0_1 = aie.tile(0, 1)
    %buf0 = aie.buffer(%tile_0_1) : memref<240xi32>

    aie.runtime_sequence() {
      %t0 = aiex.dma_configure_task(%tile_0_1, MM2S, 0) {
          aie.dma_bd(%buf0 : memref<240xi32> offset = 0 len = 16 sizes = [3, 2, 2, 4] strides = [16, 8, 4, 1]) {bd_id = 0 : i32}
          aie.end
      }
    }
  }
}
