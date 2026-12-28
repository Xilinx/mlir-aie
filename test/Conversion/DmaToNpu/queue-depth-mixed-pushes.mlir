// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: aie-opt --aie-dma-tasks-to-npu --aie-lower-dma-channel-reset --aie-dma-to-npu --split-input-file %s | FileCheck %s

// Compiler-generated resident-channel rearm pushes count too. Four later raw
// starts fill the channel; the last one must be guarded.
// CHECK-LABEL: @rearm
// CHECK-COUNT-4: aiex.npu.write32
// CHECK: aiex.npu.maskpoll
// CHECK: aiex.npu.write32
// CHECK-NOT: aiex.npu.maskpoll
aie.device(npu2) {
  %tile = aie.tile(0, 3)
  %pl = aie.lock(%tile, 0) {init = 1 : i32}
  %cl = aie.lock(%tile, 1) {init = 0 : i32}
  aie.objectfifo_rearm_binding @binding channels(%tile : index) locks(%pl, %cl : index, index) {channel_dirs = array<i32: 0>, channel_indices = array<i32: 0>, lock_inits = array<i32: 1, 0>, head_bd_ids = array<i32: 5>, repeat_counts = array<i32: 0>}
  aie.runtime_sequence @rearm() {
    %c0 = arith.constant 0 : i32
    aiex.dma_channel_reset_for(@binding)
    aiex.npu.push_queue (0, 3, S2MM:0) bd_id %c0 repeat %c0 {issue_token = false} : i32, i32
    aiex.npu.push_queue (0, 3, S2MM:0) bd_id %c0 repeat %c0 {issue_token = false} : i32, i32
    aiex.npu.push_queue (0, 3, S2MM:0) bd_id %c0 repeat %c0 {issue_token = false} : i32, i32
    aiex.npu.push_queue (0, 3, S2MM:0) bd_id %c0 repeat %c0 {issue_token = false} : i32, i32
  }
}
