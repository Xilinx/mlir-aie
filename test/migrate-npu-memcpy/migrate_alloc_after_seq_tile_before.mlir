// migrate_alloc_after_seq_tile_before.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When the tile SSA value is defined BEFORE the runtime_sequence, the
// allocation declaration may appear after the sequence without causing a
// dominance failure in aie-substitute-shim-dma-allocations.  Symbol lookup
// is order-independent; only the SSA tile operand must dominate.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence
// CHECK: = aiex.dma_configure_task_for @alloc {

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  // tile defined BEFORE the runtime_sequence
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
  // allocation appears AFTER the sequence — tile is already defined above, so OK
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
}
