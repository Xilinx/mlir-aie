// refuse_expected_diag.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When an expected-* annotation targets a memcpy op directly, that op is
// refused (stays as-is) while other memcpy ops in the same file are rewritten.
// Exit code is 2 (refusal occurred).  The report shows exactly 1 migration and
// 1 refusal; the refused memcpy text is preserved verbatim in the output.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: 1 migrated
// REPORT: REFUSE
// REPORT: expected-* annotation targets this op

// Verify the refused memcpy is still in the output verbatim.
// PRESERVED: aiex.npu.dma_memcpy_nd

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc1 (%shim, MM2S, 0)
  aie.shim_dma_allocation @alloc2 (%shim, S2MM, 0)
  aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<32xi32>) {
    // expected-error @+1 {{some expected error on this memcpy}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc1} : memref<32xi32>
    aiex.npu.dma_wait {symbol = @alloc1}
    aiex.npu.dma_memcpy_nd(%arg1[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 1 : i64, metadata = @alloc2} : memref<32xi32>
    aiex.npu.dma_wait {symbol = @alloc2}
  }
}
