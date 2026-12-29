// refuse_different_block.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// memcpy in scf.for body, dma_wait outside → different blocks → refused.
// No bd_id on the memcpy to avoid the pinned-id-in-scf.for refusal first.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: REFUSE
// REPORT: different block
// PRESERVED: aiex.npu.dma_memcpy_nd

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {metadata = @alloc} : memref<64xi32>
    }
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
