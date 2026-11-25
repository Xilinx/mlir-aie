//===- reserve_bd_ids_pairing.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-assign-runtime-sequence-bd-ids %s | FileCheck %s

// A release closes a reservation of the same tile and ids as BD assignment
// holds them: the tile by its coordinates, through either of two tile ops
// for (0, 0), and the ids as a set, [1, 0] for [0, 1]. The task after the
// release takes id 0.

// CHECK-LABEL: aie.runtime_sequence @seq
// CHECK-NOT:   aiex.{{(reserve|release)}}_bd_ids
// CHECK:       aie.dma_bd({{.*}}) {bd_id = 0 : i32}
module {
  aie.device(npu2) {
    %a = aie.tile(0, 0)
    %b = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<8xi32>) {
      aiex.reserve_bd_ids(%a) [0, 1]
      aiex.release_bd_ids(%b) [1, 0]
      %t = aiex.dma_configure_task(%a, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<8xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
