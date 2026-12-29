// issue_token_rule.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If original memcpy had issue_token = true (and no wait), configure
// task inherits issue_token = true.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: @with_original_token
// CHECK: } {issue_token = true}
// CHECK: aiex.dma_start_task
// CHECK: aiex.dma_free_task

aie.device(npu1_1col) @with_original_token {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc, issue_token = true} : memref<64xi32>
  }
}
