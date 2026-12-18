//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aiecc --get=npu_lowered.mlir --output-dir=%t.d --tmpdir=%t.d/work %s
// RUN: FileCheck %s < %t.d/npu_lowered.mlir

// aiecc uses this DMA-lowering stage for both static and parameterized output.
// Check the driver's shared lowering rather than a separate in-process pipeline.

// The dma_memcpy_nd became a blockwrite of BD words + an address_patch for the
// host buffer, and the dma_wait a sync -- i.e. the whole pass list ran, not
// just the first pass that happens to accept this input.
// CHECK-LABEL: aie.runtime_sequence @seq
// CHECK: aiex.npu.blockwrite
// CHECK: aiex.npu.address_patch({{.*}}) {addr = 118788 : ui32, arg_idx = 0 : i32}
// CHECK: aiex.npu.write32
// CHECK: aiex.npu.sync

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @alloc0 {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 8) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
