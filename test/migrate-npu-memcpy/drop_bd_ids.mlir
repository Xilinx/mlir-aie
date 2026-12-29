// drop_bd_ids.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// With --drop-bd-ids, the bd_id attribute is omitted from aie.dma_bd.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py --drop-bd-ids %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// aie-opt prints {} only when attrs present; without bd_id the attr dict is empty.
// CHECK-LABEL: aie.runtime_sequence
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32> offset = 0 len = 64)
// CHECK-NOT: bd_id = 5

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 5 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
