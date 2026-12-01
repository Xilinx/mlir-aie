// refuse_annot_absolute.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// An expected-* annotation with an absolute line anchor (@<number>) causes
// the whole chunk to be refused: a memcpy rewrite shifts subsequent line
// numbers, which would invalidate the absolute target.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: REFUSE
// REPORT: absolute line anchor
// PRESERVED: aiex.npu.dma_memcpy_nd

// expected-error @30 {{some error at an absolute line number}}
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
