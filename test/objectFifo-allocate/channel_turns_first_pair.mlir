// RUN: aie-opt --aie-objectfifo-split --aie-objectfifo-verify --aie-assign-packet-ids --aie-objectfifo-allocate %s | FileCheck %s
// RUN: aie-opt --aie-objectfifo-split --aie-objectfifo-verify --aie-assign-packet-ids --aie-objectfifo-allocate -debug-only=aie-objectfifo-allocate %s 2>&1 >/dev/null | FileCheck %s --check-prefix=WHY
// RUN: aie-opt --aie-objectFifo-stateful-transform --aie-assign-bd-ids --aie-assign-lock-ids %s -o /dev/null
// REQUIRES: asserts

// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A core reading four mem tile forwards on two S2MM channels: core p feeds b,
// core q feeds a and f, a shim feeds e. Led by f with e, the turns leave a and
// b unable to pair (two cores feed them) and {f, e} with a past the core's BD
// ids, so allocation undoes them and leads with the next pair: f with a, then
// e with b, spare both channels, and the chains fit the core's BD ids.
// WHY: stuck: undoing the turns that followed 1 first pair(s)
// CHECK-DAG: aie.objectfifo.dma_endpoint @f__cons__dma({{.*}}turns = [@f__cons__dma, @a__cons__dma, @a__cons__dma]}
// CHECK-DAG: aie.objectfifo.dma_endpoint @e__cons__dma({{.*}}turns = [@e__cons__dma, @b__cons__dma]}
module @first_pair_undone {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %p = aie.tile(1, 2)
    %q = aie.tile(2, 2)
    aie.objectfifo @b_in(%p, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@b_in] -> [@b] ([] [])
    aie.objectfifo @e_in(%s1, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @e(%m, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@e_in] -> [@e] ([] [])
    aie.objectfifo @a_in(%q, {%m}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m, {%core}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@a_in] -> [@a] ([] [])
    aie.objectfifo @f_in(%q, {%m}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @f(%m, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@f_in] -> [@f] ([] [])
    aie.core(%p) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pb_0, %pb_1 = aie.objectfifo.acquire @b_in(Produce, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @b_in(Produce, 2)
      }
      aie.end
    }
    aie.core(%q) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %pa_0, %pa_1 = aie.objectfifo.acquire @a_in(Produce, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @a_in(Produce, 2)
        %pf_0 = aie.objectfifo.acquire @f_in(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @f_in(Produce, 1)
      }
      aie.end
    }
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %v0_0, %v0_1 = aie.objectfifo.acquire @e(Consume, 2) : memref<16xi32>, memref<16xi32>
        %v1_0 = aie.objectfifo.acquire @f(Consume, 1) : memref<16xi32>
        %v2_0, %v2_1 = aie.objectfifo.acquire @a(Consume, 2) : memref<16xi32>, memref<16xi32>
        %v3_0, %v3_1 = aie.objectfifo.acquire @b(Consume, 2) : memref<16xi32>, memref<16xi32>
        aie.objectfifo.release @e(Consume, 2)
        aie.objectfifo.release @a(Consume, 2)
        aie.objectfifo.release @f(Consume, 1)
        aie.objectfifo.release @b(Consume, 2)
      }
      aie.end
    }
  }
}
