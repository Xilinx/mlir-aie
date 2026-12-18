//===- npu3-repeat-split.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// RUN: aie-opt --aie-split-long-repeats --verify-diagnostics --split-input-file %s -o /dev/null

// An npu3 queue push carries 4096 runs. The split warns past the channel's own
// queue depth, 8 on a ControlMM2S channel and 16 on a data channel. npu3 has
// no pollable task-queue occupancy register, so nothing waits for the queue.

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @control(%arg0 : memref<64xi32>) {
    %task = aiex.dma_configure_task(%shim, ControlMM2S, 1) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 4) {bd_id = 3 : i32}
      aie.end
    } {repeat_count = 32768 : i32}
    // expected-warning@+1 {{repeat count 32768 needs 9 queue pushes, more than the 8 the channel's queue holds, and this target reports no pollable task-queue occupancy register for the sequence to wait on}}
    aiex.dma_start_task(%task)
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @data(%arg0 : memref<64xi32>) {
    %task = aiex.dma_configure_task(%shim, MM2S, 0) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
      aie.end
    } {repeat_count = 32768 : i32}
    aiex.dma_start_task(%task)
    %task2 = aiex.dma_configure_task(%shim, MM2S, 1) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64)
      aie.end
    } {repeat_count = 65536 : i32}
    // expected-warning@+1 {{repeat count 65536 needs 17 queue pushes, more than the 16 the channel's queue holds}}
    aiex.dma_start_task(%task2)
  }
}
