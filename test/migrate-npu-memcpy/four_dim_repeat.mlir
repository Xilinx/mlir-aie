// four_dim_repeat.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// s3=4 → repeat_count=3; inner sizes [s2,s1,s0]=[2,8,16]; len=2*8*16=256
// CHECK-LABEL: aie.runtime_sequence
// CHECK: = aiex.dma_configure_task_for @buf {
// CHECK:   aie.dma_bd(%{{.*}} : memref<4096xi32> offset = 0 len = 256 sizes = [2, 8, 16] strides = [128, 16, 1]) {bd_id = 2 : i32}
// CHECK:   aie.end
// CHECK: } {issue_token = true, repeat_count = 3 : i32}
// CHECK: aiex.dma_start_task
// CHECK: aiex.dma_await_task

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @buf (%shim, S2MM, 0)
  aie.runtime_sequence(%arg0: memref<4096xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][4, 2, 8, 16][0, 128, 16, 1]) {id = 2 : i64, metadata = @buf} : memref<4096xi32>
    aiex.npu.dma_wait {symbol = @buf}
  }
}
