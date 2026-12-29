// annot_unrelated_op.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// An expected-* annotation that targets an op unrelated to any memcpy/wait
// (here it targets aie.device, several lines before the memcpy) does NOT
// block migration.  Exit code is 0 and the report shows 1 migrated, 0 refusals.
//
// RUN: %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=MIGRATED

// REPORT: 1 migrated, 0 refusals (clean)

// Verify that the new task syntax is present in the output.
// MIGRATED: = aiex.dma_configure_task_for @alloc
// MIGRATED: aie.dma_bd
// MIGRATED: aiex.dma_start_task
// MIGRATED: aiex.dma_await_task

// (This annotation is on aie.device, not on the memcpy.  The memcpy is
//  several lines below and not in the annotation's target range.)
// expected-warning @below {{some unrelated warning on aie.device}}
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
