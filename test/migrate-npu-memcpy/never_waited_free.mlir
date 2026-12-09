// never_waited_free.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// No wait → dma_free_task emitted; issue_token NOT set.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence
// CHECK: = aiex.dma_configure_task_for @alloc
// CHECK-NOT: issue_token = true
// CHECK: aiex.dma_start_task
// CHECK: aiex.dma_free_task

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
  }
}
