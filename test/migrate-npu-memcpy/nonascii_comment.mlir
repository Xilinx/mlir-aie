// nonascii_comment.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A source file with a non-ASCII character in a comment must not cause a
// UnicodeEncodeError when the tool writes migrated text to stdout on a
// cp1252 console (Windows default).  PYTHONIOENCODING=cp1252:strict
// reproduces the Windows failure on Linux.
//
// RUN: env PYTHONIOENCODING=cp1252:strict %python \
// RUN:   %S/../../python/utils/migrate_npu_memcpy.py %s > %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// CHECK-LABEL: aie.runtime_sequence
// CHECK: aiex.dma_configure_task_for @alloc

// Non-ASCII in a comment: → (U+2192, not in cp1252, triggers cp1252 encode error)
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
