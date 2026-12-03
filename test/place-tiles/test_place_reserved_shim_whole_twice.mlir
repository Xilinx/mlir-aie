//===- test_place_reserved_shim_whole_twice.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-place-tiles %s 2>&1 | FileCheck %s
// RUN: not aie-opt --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>&1 | FileCheck %s
// RUN: not aie-opt --aie-place-tiles='placer=sa_placer sa-seed=2' %s 2>&1 | FileCheck %s

// One shim reserving ids 0..3 twice for its whole sequence: BD assignment
// refuses two such reservations of one id on a tile, whoever owns them, so
// the placer does too, naming the clash as the shim's own.
// CHECK: error: its runtime sequence reserves buffer descriptor ids that its own transfers or reservations still hold on (0, 0), where ids 0..3 are reserved by @sequence
module @own_twice {
  aie.device(npu2_1col) {
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %g0 = aie.logical_tile<ShimNOCTile>(0, 0)
    aie.objectfifo @a(%g0, {%c0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.core(%c0) {
      %0 = aie.objectfifo.acquire @a(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.end
    }
    aie.runtime_sequence(%x: memref<64xi32>) {
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      aiex.reserve_bd_ids(%g0) [0, 1, 2, 3]
      %t = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
