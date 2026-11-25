//===- test_sa_lock_in_place_readers.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles="placer=sa_placer sa-seed=1" --mlir-pass-statistics %s -o %t 2> %t.err
// RUN: FileCheck %s --input-file=%t.err
// RUN: aie-opt --aie-objectfifo-split --aie-objectfifo-allocate %t | FileCheck %s --check-prefix=ALLOC

// @l fills its distribute's pool in place on (0, 2) (linkedInPlace), its two
// other readers far off: the pool holds the distribute's two pieces and one
// segment for the broadcast to both, and keeps no producer pool of its own;
// each far reader keeps its own. The annealing placer counts the groups the
// split and allocation make: three on (0, 2), @o1's, @w's and the two far
// readers', seven.
// CHECK: 7 sa-lock-groups
// ALLOC-COUNT-7: __prodlock{{[0-9]+}} = aie.lock
// ALLOC-NOT: __prodlock{{[0-9]+}} = aie.lock

module @in_place_readers {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 3)
    %b = aie.tile(1, 2)
    %f1 = aie.tile(5, 5)
    %f2 = aie.tile(6, 5)
    aie.objectfifo @l(%t, {%t, %f1, %f2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    %x = aie.logical_tile<CoreTile>(?, ?)
    %s = aie.tile(7, 0)
    aie.objectfifo @w(%s, {%x}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.allocate @l (%t)
    aie.objectfifo.allocate @o0 (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      aie.end
    }
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @o0(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<8xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
    aie.core(%f1) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
    aie.core(%f2) {
      %0 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
      aie.end
    }
    aie.core(%x) {
      %0 = aie.objectfifo.acquire @w(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @w(Consume, 1)
      aie.end
    }
  }
}
