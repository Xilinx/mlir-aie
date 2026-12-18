//===- decompose_large_dma_task_length.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// aie-decompose-large-dma-bd keeps each execution of a task BD within the
// tile's buffer_length, and lowers a contiguous BD as one length only in a
// form the lowering takes as one.
//
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-decompose-large-dma-bd))' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-decompose-large-dma-bd,aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu))' \
// RUN:   --split-input-file %s | FileCheck %s --check-prefix=LOWERED

// A contiguous memtile BD longer than the 17-bit buffer_length is decomposed,
// not left to the lowering as one length. 64 executions of 2048 words.
// CHECK-LABEL: @contiguous_too_long
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 2048 sizes = [64, 32, 2, 32] strides = [2048, 64, 32, 1])
// CHECK:         repeat_count = 63
// LOWERED-LABEL: @contiguous_too_long
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 2048 : i32
// LOWERED-SAME:      iteration_size = 63 : i32
module @contiguous_too_long {
  aie.device(npu2) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<131072xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<131072xi32> offset = 0 len = 131072 sizes = [1, 64, 32, 64] strides = [0, 2048, 64, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// A non-contiguous one whose d0..d2 sizes each fit their wraps, but not
// their product, moves extent into the iteration dimension.
// CHECK-LABEL: @strided_too_long
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 65536 sizes = [2, 64, 32, 32] strides = [64, 1, 1, 1])
// CHECK:         repeat_count = 1
// LOWERED-LABEL: @strided_too_long
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 65536 : i32
// LOWERED-SAME:      iteration_size = 1 : i32
module @strided_too_long {
  aie.device(npu2) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<131072xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<131072xi32> offset = 0 len = 131072 sizes = [1, 128, 32, 32] strides = [0, 1, 1, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// The same on a core tile, whose buffer_length has 14 bits.
// CHECK-LABEL: @core_too_long
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 1024 sizes = [16, 32, 2, 16] strides = [1024, 32, 16, 1])
// CHECK:         repeat_count = 15
// LOWERED-LABEL: @core_too_long
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 1024 : i32
// LOWERED-SAME:      iteration_size = 15 : i32
module @core_too_long {
  aie.device(npu1) {
    %tile = aie.tile(0, 2)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<16384xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<16384xi32> offset = 0 len = 16384 sizes = [1, 16, 32, 32] strides = [0, 1024, 32, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// Off a shim NOC tile, a contiguous BD lowers as one length only in the
// [len, 1, 1] form, so one whose d1 is past its wrap is put in that form.
// CHECK-LABEL: @contiguous_past_wraps
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 131056 sizes = [1, 1, 1, 131056] strides = [0, 0, 0, 1])
// LOWERED-LABEL: @contiguous_past_wraps
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 131056 : i32
// LOWERED-SAME:      d0_size = 0 : i32
module @contiguous_past_wraps {
  aie.device(npu2) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<131072xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<131072xi32> offset = 0 len = 131056 sizes = [1, 8191, 16] strides = [0, 16, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
