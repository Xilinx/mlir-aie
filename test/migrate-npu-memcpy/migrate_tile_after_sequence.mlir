// migrate_tile_after_sequence.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When both aie.tile and aie.shim_dma_allocation appear AFTER the
// aie.runtime_sequence in the device body, migration succeeds and
// aie-substitute-shim-dma-allocations hoists the tile to preserve dominance.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt --aie-substitute-shim-dma-allocations %t.mlir | FileCheck %s

// CHECK-LABEL: aie.device(npu1_1col)
// CHECK: %[[TILE:.*]] = aie.tile(0, 0)
// CHECK: aie.runtime_sequence
// CHECK: aiex.dma_configure_task(%[[TILE]], MM2S, 0)
// CHECK: aiex.dma_start_task
// CHECK: aiex.dma_free_task

module {
  aie.device(npu1_1col) {
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @late_alloc} : memref<64xi32>
    }
    // Tile and allocation appear after the runtime_sequence that uses them.
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @late_alloc (%shim, MM2S, 0)
  }
}
