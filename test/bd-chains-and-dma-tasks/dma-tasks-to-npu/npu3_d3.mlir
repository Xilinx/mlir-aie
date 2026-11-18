//===- npu3_d3.mlir --------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 memtile and shim BDs have a fourth addressing dimension (d3). Five
// entries [iteration, d3, d2, d1, d0], or four alongside the iteration
// attribute, program it: the BD wraps d2 and steps d3, and buffer_length
// covers all four dimensions. The BD words equal what aie-codegen writes for
// the same descriptor.

// RUN: aie-opt --split-input-file --aie-dma-tasks-to-npu %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-dma-tasks-to-npu --aie-dma-to-npu %s | FileCheck %s --check-prefix=WORDS

// Shim S2MM 0: d0 1280, d1 2 x 2560, d2 3 x 3686400, d3 720 x 5120 (words);
// the iteration entry is 1. buffer_length covers all four dimensions.
// CHECK-LABEL: @shim_d3
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 5529600 : i32
// CHECK-SAME: d0_size = 1280 : i32
// CHECK-SAME: d1_size = 2 : i32, d1_stride = 2560 : i32
// CHECK-SAME: d2_size = 3 : i32, d2_stride = 3686400 : i32
// CHECK-SAME: d3_size = 720 : i32, d3_stride = 5120 : i32
// CHECK-SAME: iteration_size = 0 : i32, iteration_stride = 0 : i32
// Word 3: burst [25:24], D1_Wrap [23:12], D2_Wrap [11:0]; word 4: D0_Wrap
// [30:19]; word 8: D3_Stepsize [31:10].
// WORDS: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 5529600, 50339843, 671088640, 2560, 3686400, 0, 5242880]>
// WORDS-LABEL: @shim_d3
aie.device(npu3) {
  %t = aie.tile(0, 0)
  aie.runtime_sequence @shim_d3(%out: memref<11059200xi32>) {
    %0 = aiex.dma_configure_task(%t, S2MM, 0) {
      aie.dma_bd(%out : memref<11059200xi32> offset = 0 len = 5529600 sizes = [1, 720, 3, 2, 1280] strides = [0, 5120, 3686400, 2560, 1]) {bd_id = 0 : i32}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%0)
    aiex.dma_await_task(%0)
  }
}

// -----

// Memtile MM2S 3: d0 16, d1 2 x 32, d2 3 x 64, d3 4 x 256.
// CHECK-LABEL: @memtile_d3
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 384 : i32
// CHECK-SAME: channel = 3 : i32
// CHECK-SAME: d2_size = 3 : i32, d2_stride = 64 : i32
// CHECK-SAME: d3_size = 4 : i32, d3_stride = 256 : i32
// CHECK-SAME: iteration_size = 0 : i32, iteration_stride = 0 : i32
// Word 5: D3_Stepsize; word 10: D2_Wrap [25:14].
// WORDS: memref.global "private" constant @blockwrite_data_0 : memref<11xi32> = dense<[0, 384, 0, 32, 64, 256, 0, 0, 0, 1049088, 49152]>
// WORDS-LABEL: @memtile_d3
// The buffer address, (0xB00000 + 7 * 0x300000) / 4, goes into word 0.
// WORDS: %[[ADDR:.*]] = arith.constant 8388608 : i32
// WORDS-NEXT: %[[REG:.*]] = arith.constant 34641392 : i32
// WORDS-NEXT: %[[MASK:.*]] = arith.constant 16777215 : i32
// WORDS-NEXT: aiex.npu.maskwrite32(%[[REG]], %[[ADDR]], %[[MASK]])
aie.device(npu3) {
  %m = aie.tile(1, 1)
  %buf = aie.buffer(%m) {address = 0 : i32} : memref<4096xi32>
  aie.runtime_sequence @memtile_d3() {
    %0 = aiex.dma_configure_task(%m, MM2S, 3) {
      aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 384 sizes = [1, 4, 3, 2, 16] strides = [0, 256, 64, 32, 1]) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}

// -----

// Four entries alongside the iteration attribute are d3..d0.
// CHECK-LABEL: @memtile_d3_iteration
// CHECK: aiex.npu.writebd
// CHECK-SAME: d3_size = 4 : i32, d3_stride = 256 : i32
// CHECK-SAME: iteration_size = 1 : i32, iteration_stride = 1024 : i32
// WORDS: memref.global "private" constant @blockwrite_data_0 : memref<11xi32> = dense<[0, 384, 0, 32, 64, 256, 1024, 0, 0, 1049088, 49153]>
// WORDS-LABEL: @memtile_d3_iteration
aie.device(npu3) {
  %m = aie.tile(1, 1)
  %buf = aie.buffer(%m) {address = 0 : i32} : memref<4096xi32>
  aie.runtime_sequence @memtile_d3_iteration() {
    %0 = aiex.dma_configure_task(%m, MM2S, 3) {
      aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 384 sizes = [4, 3, 2, 16] strides = [256, 64, 32, 1]) {bd_id = 5 : i32, iteration = #aie.bd_iteration<size = 2, stride = 1024, current = 0>}
      aie.end
    } {repeat_count = 1 : i32}
    aiex.dma_start_task(%0)
  }
}

// -----

// A d3 of size 1 needs no fourth dimension: the BD is that of the four-entry
// [1, 3, 2, 16] form.
// CHECK-LABEL: @memtile_unit_d3
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 96 : i32
// CHECK-SAME: channel = 3 : i32
// CHECK-SAME: d2_zero_before = 0 : i32, direction = 1 : i32
// CHECK: aiex.npu.writebd
// CHECK-SAME: buffer_length = 96 : i32
// CHECK-SAME: channel = 4 : i32
// CHECK-SAME: d2_zero_before = 0 : i32, direction = 1 : i32
// WORDS: memref.global "private" constant @blockwrite_data_0 : memref<11xi32> = dense<[0, 96, 0, 32, 64, 0, 0, 0, 0, 1049088, 0]>
// WORDS-LABEL: @memtile_unit_d3
aie.device(npu3) {
  %m = aie.tile(1, 1)
  %buf = aie.buffer(%m) {address = 0 : i32} : memref<4096xi32>
  aie.runtime_sequence @memtile_unit_d3() {
    %0 = aiex.dma_configure_task(%m, MM2S, 3) {
      aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 96 sizes = [1, 1, 3, 2, 16] strides = [0, 0, 64, 32, 1]) {bd_id = 5 : i32}
      aie.end
    }
    %1 = aiex.dma_configure_task(%m, MM2S, 4) {
      aie.dma_bd(%buf : memref<4096xi32> offset = 0 len = 96 sizes = [1, 3, 2, 16] strides = [0, 64, 32, 1]) {bd_id = 5 : i32}
      aie.end
    }
    aiex.dma_start_task(%0)
    aiex.dma_start_task(%1)
  }
}
