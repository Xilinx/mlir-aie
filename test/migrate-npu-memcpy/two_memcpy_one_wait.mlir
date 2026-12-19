// two_memcpy_one_wait.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One wait for two consecutive memcpys on the same symbol:
// last task → dma_await_task; first task → dma_free_task deferred until after
// the paired dma_await_task completes.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence
// CHECK: [[T0:%.*]] = aiex.dma_configure_task_for @alloc {
// CHECK:   aie.dma_bd(%{{.*}} : memref<128xi32> offset = 0 len = 64) {bd_id = 0 : i32}
// CHECK: aiex.dma_start_task([[T0]])
// CHECK-NOT: aiex.dma_free_task
// CHECK: [[T1:%.*]] = aiex.dma_configure_task_for @alloc {
// CHECK:   aie.dma_bd(%{{.*}} : memref<128xi32> offset = 64 len = 64) {bd_id = 1 : i32}
// CHECK: } {issue_token = true}
// CHECK: aiex.dma_start_task([[T1]])
// CHECK: aiex.dma_await_task([[T1]])
// CHECK: aiex.dma_free_task([[T0]])

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<128xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<128xi32>
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 64][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @alloc} : memref<128xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
