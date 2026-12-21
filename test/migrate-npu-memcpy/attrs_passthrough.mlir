// attrs_passthrough.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// burst_length and axcache pass through (with i64→i32 type conversion).
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: aie-opt %t.mlir | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32> offset = 0 len = 64)
// CHECK-SAME: axcache = 15 : i32
// CHECK-SAME: bd_id = 0 : i32
// CHECK-SAME: burst_length = 4 : i32

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc, burst_length = 4 : i64, axcache = 15 : i64} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
