// refuse_long_scf_if_header.mlir -*- MLIR -*-
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// When the scf.for iter_args list is long enough that `scf.for` is more than
// 200 characters before the opening `{`, the old 200-char look-behind snippet
// would miss the keyword.  The proper backward scan must still correctly detect
// that the memcpy is inside a scf.for loop.
//
// RUN: not %python %S/../../python/utils/migrate_npu_memcpy.py --report text %s > %t.mlir 2> %t.err
// RUN: FileCheck %s --input-file=%t.err --check-prefix=REPORT
// RUN: FileCheck %s --input-file=%t.mlir --check-prefix=PRESERVED

// REPORT: REFUSE
// REPORT: scf.for
// PRESERVED: aiex.npu.dma_memcpy_nd

aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  // The iter_args list below makes the opening `{` more than 200 characters
  // away from the keyword `scf.for` on the same line (old 200-char look-behind
  // fails to include `scf.for`; backward paren-balanced scan handles it).
  aie.runtime_sequence(%arg0: memref<64xi32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %rA, %rB, %rC, %rD, %rE = scf.for %iv = %c0 to %n step %c1 iter_args(%i0 = %c0, %i1 = %c0, %i2 = %c0, %i3 = %c0, %i4 = %c0, %i5 = %c0, %i6 = %c0, %i7 = %c0, %i8 = %c0, %i9 = %c0, %iA = %c0, %iB = %c0, %iC = %c0, %iD = %c0, %iE = %c0) -> (index, index, index, index, index, index, index, index, index, index, index, index, index, index, index) {
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<64xi32>
      scf.yield %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7, %i8, %i9, %iA, %iB, %iC, %iD, %iE : index, index, index, index, index, index, index, index, index, index, index, index, index, index, index
    }
  }
}
