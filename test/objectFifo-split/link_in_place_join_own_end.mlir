//===- link_in_place_join_own_end.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s
// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s --check-prefix=NOCORE

// @l, filled in place for its distribute on %t, is also a join's input there
// (its end 1, claimed by the join), and %t's core reads it through its own end
// 2. The join's end is the join's: it moves by DMA into the join's pool from
// the broadcast segment, and the core drains a reader segment of its own; no
// core endpoint stands for the join's end, so nothing leaves the join's first
// segment unfilled.

// NOCORE-NOT:  core_endpoint @l__cons1(
// CHECK-LABEL: module @join_own_end
// CHECK-DAG:   aie.objectfifo.dma_endpoint @l__prod__dma(%{{.*}}) drains @l__cons0__pool {fifoName = "l", segments = [@s0]}
// CHECK-DAG:   aie.objectfifo.dma_endpoint @l__cons1__dma(%{{.*}}) fills @j__pool {fifoName = "l", segments = [@s0]}
// CHECK-DAG:   aie.objectfifo.core_endpoint @l__cons2(%{{.*}}) drains @l__cons0__pool {segments = [@s1]}
// CHECK-DAG:   aie.route from @l__prod__dma to [@l__cons1__dma]
// CHECK-DAG:   aie.objectfifo.acquire @l__cons2(1)
module @join_own_end {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    %a = aie.tile(0, 3)
    %b = aie.tile(0, 4)
    %c = aie.tile(0, 5)
    %d = aie.tile(0, 0)
    aie.objectfifo @l(%t, {%t, %t, %t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @m(%d, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%t, {%a}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @o1(%t, {%b}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @j(%t, {%c}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@l] -> [@o0, @o1] ([] [0, 8])
    aie.objectfifo.link [@l, @m] -> [@j] ([0, 16] [])
    aie.objectfifo.allocate @l (%t)
    aie.core(%t) {
      %0 = aie.objectfifo.acquire @l(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @l(Produce, 1)
      %1 = aie.objectfifo.acquire @l(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @l(Consume, 1)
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
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @j(Consume, 1) : memref<32xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}
