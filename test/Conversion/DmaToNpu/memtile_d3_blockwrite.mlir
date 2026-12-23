//===- memtile_d3_blockwrite.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-buffer-addresses --aie-dma-tasks-to-npu --aie-dma-to-npu %s | FileCheck %s

// The BD words of an AIE2 memtile BD with a d3. Steps are encoded less one.
//   word 0  Buffer_Length                          48
//   word 2  D0_Wrap[26:17] 4, D0_Stepsize 0        4 << 17 = 524288
//   word 3  D1_Wrap 2, D1_Stepsize 3               (2 << 17) | 3 = 262147
//   word 4  D2_Wrap 2, D2_Stepsize 7               (2 << 17) | 7 = 262151
//   word 5  D3_Stepsize[16:0] 15                   15
//   word 6  Iteration_Wrap[22:17] 4, Stepsize 47   (4 << 17) | 47 = 524335
//   word 7  Valid_BD[31]                           0x80000000

// CHECK-LABEL: aie.device(npu1)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<8xi32> = dense<[48, 0, 524288, 262147, 262151, 15, 524335, -2147483648]>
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

// The NCHW to NHWC BD of test/npu-xrt/memtile_dmas/dma_configure_task_d3:
// sizes [2, 2, 3, 8, 4], strides [192, 96, 8, 1, 24].
//   word 0  Buffer_Length 4 * 8 * 3 * 2            192
//   word 2  D0_Wrap 4, D0_Stepsize 24 - 1          (4 << 17) | 23 = 524311
//   word 3  D1_Wrap 8, D1_Stepsize 1 - 1           8 << 17 = 1048576
//   word 4  D2_Wrap 3, D2_Stepsize 8 - 1           (3 << 17) | 7 = 393223
//   word 5  D3_Stepsize 96 - 1                     95
//   word 6  Iteration_Wrap 2 - 1, Stepsize 191     (1 << 17) | 191 = 131263
//   word 7  Valid_BD                               0x80000000

// CHECK-LABEL: aie.device(npu2_1col)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<8xi32> = dense<[192, 0, 524311, 1048576, 393223, 95, 131263, -2147483648]>
module {
  aie.device(npu2_1col) {
    %tile_0_1 = aie.tile(0, 1)
    %buff = aie.buffer(%tile_0_1) : memref<384xi32>

    aie.runtime_sequence() {
      %t2 = aiex.dma_configure_task(%tile_0_1, MM2S, 0) {
        aie.dma_bd(%buff : memref<384xi32> offset = 0 len = 192 sizes = [2, 2, 3, 8, 4] strides = [192, 96, 8, 1, 24]) {bd_id = 1 : i32}
        aie.end
      } {repeat_count = 1 : i32}
    }
  }
}
