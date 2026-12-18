//===- decompose_large_dma_task_d3_fallback.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A five-entry memtile BD whose length covers d0..d3 runs d3 within one
// execution. Where it does not fit a BD with a d3, aie-decompose-large-dma-bd
// gives each d3 index an execution of its own and scales the repeat counts by
// d3, so that every push still moves all of d3. A padded one that fits is left
// alone.
//
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-normalize-dma-bd-dims,aie-decompose-large-dma-bd))' \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='any(aie.device(aie-normalize-dma-bd-dims,aie-decompose-large-dma-bd,aie-assign-runtime-sequence-bd-ids,aie-dma-tasks-to-npu))' \
// RUN:   --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=LOWERED

// d0 is past the 1023 wrap. Each push moves [0, 1024) and [2048, 3072): the
// two executions of d3. Two pushes are four executions of the rewrite.
// CHECK-LABEL: @wrap_too_wide
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 1024 sizes = [2, 1, 2, 512] strides = [2048, 0, 512, 1])
// CHECK:         } {issue_token = true, repeat_count = 3 : i32}
// LOWERED-LABEL: @wrap_too_wide
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 1024 : i32
// LOWERED:         aiex.npu.push_queue(0, 1, MM2S : 0) bd_id %{{.*}} repeat %c3_i32
module @wrap_too_wide {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<8192xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<8192xi32> offset = 0 len = 2048 sizes = [2, 2, 1, 1, 1024] strides = [0, 2048, 0, 0, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true, repeat_count = 1 : i32}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// As above with an iteration of stride 4096: the pieces go out as separate
// tasks, which together move all four 1024-word runs.
// CHECK-LABEL: @separate_tasks
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 1024 sizes = [2, 1, 2, 512] strides = [2048, 0, 512, 1])
// CHECK:         } {repeat_count = 1 : i32}
// CHECK:         aie.dma_bd({{.*}} offset = 4096 len = 1023
// CHECK:         aie.dma_bd({{.*}} offset = 5119 len = 1
// CHECK:         aie.dma_bd({{.*}} offset = 6144 len = 1023
// CHECK:         aie.dma_bd({{.*}} offset = 7167 len = 1
// CHECK:         } {issue_token = true}
// LOWERED-LABEL: @separate_tasks
module @separate_tasks {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<8192xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<8192xi32> offset = 0 len = 2048 sizes = [2, 2, 1, 1, 1024] strides = [4096, 2048, 0, 0, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true, repeat_count = 1 : i32}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// d0..d2 padding fits a BD with a d3, which has no d3 pad field.
// CHECK-LABEL: @padded
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 60 sizes = [1, 2, 2, 3, 4] strides = [0, 32, 12, 4, 1] pad [<const_pad_before = 1, const_pad_after = 0>])
// LOWERED-LABEL: @padded
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 60 : i32
// LOWERED-SAME:      d0_zero_before = 1 : i32
// LOWERED-SAME:      d2_size = 2 : i32
// LOWERED-SAME:      d3_size = 2 : i32
module @padded {
  aie.device(npu1) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<64xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 60 sizes = [1, 2, 2, 3, 4] strides = [0, 32, 12, 4, 1] pad [<const_pad_before = 1, const_pad_after = 0>]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// The length is past the memtile's 17-bit buffer_length, so the BD does not fit
// with its d3 and splits into two executions of 65536 words each.
// CHECK-LABEL: @too_long
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 65536 sizes = [2, 64, 32, 32] strides = [1, 1, 1, 1])
// LOWERED-LABEL: @too_long
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 65536 : i32
// LOWERED:         aiex.npu.push_queue(0, 1, MM2S : 0) bd_id %{{.*}} repeat %c1_i32
module @too_long {
  aie.device(npu2) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<131072xi32>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<131072xi32> offset = 0 len = 131072 sizes = [1, 2, 64, 32, 32] strides = [0, 1, 1, 1, 1]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// A unit d3's stride is unused, so it need not be a whole number of granules:
// the padded BD fits as it is and lowers without its d3.
// CHECK-LABEL: @unit_d3_padded
// CHECK:         aie.dma_bd({{.*}} offset = 0 len = 48 sizes = [1, 1, 2, 3, 4] strides = [0, 1, 12, 4, 1] pad
// LOWERED-LABEL: @unit_d3_padded
// LOWERED:         aiex.npu.writebd
// LOWERED-SAME:      buffer_length = 12 : i32
// LOWERED-SAME:      d0_zero_before = 1 : i32
module @unit_d3_padded {
  aie.device(npu2) {
    %tile = aie.tile(0, 1)
    %buf = aie.buffer(%tile) {address = 0 : i32} : memref<64xi8>
    aie.runtime_sequence() {
      %t = aiex.dma_configure_task(%tile, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi8> offset = 0 len = 48 sizes = [1, 1, 2, 3, 4] strides = [0, 1, 12, 4, 1] pad [<const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 0, const_pad_after = 0>, <const_pad_before = 4, const_pad_after = 0>]) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
