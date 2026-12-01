// refuse_alloc_after_sequence.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When aie.shim_dma_allocation appears AFTER the aie.runtime_sequence in the
// device body (unusual but legal MLIR ordering), the migration tool refuses:
// aie-substitute-shim-dma-allocations would create an SSA value (%tile) used
// in the runtime_sequence body, violating dominance because %tile is defined
// later in the same block.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: REFUSE
// REPORT: defined after the runtime_sequence
// PRESERVED: aiex.npu.dma_memcpy_nd

module {
  aie.device(npu1_1col) {
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @late_alloc} : memref<64xi32>
    }
    // Allocation appears after the runtime_sequence that uses it.
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @late_alloc (%shim, MM2S, 0)
  }
}
