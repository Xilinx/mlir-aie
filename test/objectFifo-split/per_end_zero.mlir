//===- per_end_zero.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s
// RUN: aie-opt --aie-objectFifo-stateful-transform %s | FileCheck %s --check-prefix=STATEFUL

// A 0 in a per-end list is spread by that end's acquires, as a single depth
// is: the end's core keeps its largest acquire plus one. A nonzero entry is
// exact, but on an out-of-order fifo, which floors it as a single depth of
// that value is, at one more than its core's largest acquire: [3, 3] keeps 3
// at ends acquiring less, and 4 at ends acquiring all 3 (@ooo_full; an
// out-of-order fifo's two ends pair up, so both do). Ends sharing a memory
// module share one pool, of the larger.

// CHECK-DAG: aie.objectfifo.pool @spread_prod__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @spread_prod__cons__pool(%{{.*}}) {depth = 4 : i32
// CHECK-DAG: aie.objectfifo.pool @spread_cons__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @spread_cons__cons__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__pool(%{{.*}}) {depth = 4 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__cons0__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__cons1__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_zero__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_zero__cons__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_given__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_given__cons__pool(%{{.*}}) {depth = 3 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_full__pool(%{{.*}}) {depth = 4 : i32
// CHECK-DAG: aie.objectfifo.pool @ooo_full__cons__pool(%{{.*}}) {depth = 4 : i32
// CHECK-DAG: aie.objectfifo.pool @shared__pool(%{{.*}}) {depth = 3 : i32

// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "spread_prod__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 3 : i32, sym_name = "spread_cons__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "bcast__cons0__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 3 : i32, sym_name = "ooo_zero__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 3 : i32, sym_name = "shared__prodlock0"}
module @per_end_zero {
  aie.device(npu2) {
    %t02 = aie.tile(0, 2)
    %t04 = aie.tile(0, 4)
    %t12 = aie.tile(1, 2)
    %t14 = aie.tile(1, 4)
    %t22 = aie.tile(2, 2)
    %t24 = aie.tile(2, 4)
    %t25 = aie.tile(2, 5)
    %t32 = aie.tile(3, 2)
    %t34 = aie.tile(3, 4)
    %t42 = aie.tile(4, 2)
    %t44 = aie.tile(4, 4)
    %t52 = aie.tile(5, 2)
    %t53 = aie.tile(5, 3)
    %t62 = aie.tile(6, 2)
    %t64 = aie.tile(6, 4)
    aie.objectfifo @spread_prod(%t02, {%t04}, [0, 4]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @spread_cons(%t12, {%t14}, [3, 0]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @bcast(%t22, {%t24, %t25}, [4, 0, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ooo_zero(%t32, {%t34}, [0, 3]) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ooo_given(%t42, {%t44}, [3, 3]) {cons_ports = [#aie.end_port<DMA : 1>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @shared(%t52, {%t53}, [0, 3]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ooo_full(%t62, {%t64}, [3, 3]) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %0 = aie.objectfifo.acquire @spread_prod(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @spread_prod(Produce, 1)
      aie.end
    }
    aie.core(%t04) {
      %0 = aie.objectfifo.acquire @spread_prod(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @spread_prod(Consume, 1)
      aie.end
    }
    aie.core(%t12) {
      %0 = aie.objectfifo.acquire @spread_cons(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @spread_cons(Produce, 1)
      aie.end
    }
    aie.core(%t14) {
      %0, %1 = aie.objectfifo.acquire @spread_cons(Consume, 2) : memref<16xi32>, memref<16xi32>
      aie.objectfifo.release @spread_cons(Consume, 2)
      aie.end
    }
    aie.core(%t22) {
      %0 = aie.objectfifo.acquire @bcast(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Produce, 1)
      aie.end
    }
    aie.core(%t24) {
      %0 = aie.objectfifo.acquire @bcast(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Consume, 1)
      aie.end
    }
    aie.core(%t25) {
      %0 = aie.objectfifo.acquire @bcast(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Consume, 1)
      aie.end
    }
    aie.core(%t32) {
      %0, %1 = aie.objectfifo.acquire @ooo_zero(Produce, 2) : memref<16xi32>, memref<16xi32>
      aie.objectfifo.release @ooo_zero(Produce, 2)
      aie.end
    }
    aie.core(%t34) {
      %0 = aie.objectfifo.acquire @ooo_zero(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @ooo_zero(Consume, 1)
      aie.end
    }
    aie.core(%t42) {
      %0 = aie.objectfifo.acquire @ooo_given(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @ooo_given(Produce, 1)
      aie.end
    }
    aie.core(%t44) {
      %0 = aie.objectfifo.acquire @ooo_given(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @ooo_given(Consume, 1)
      aie.end
    }
    aie.core(%t62) {
      %0, %1, %2 = aie.objectfifo.acquire @ooo_full(Produce, 3) : memref<16xi32>, memref<16xi32>, memref<16xi32>
      aie.objectfifo.release @ooo_full(Produce, 3)
      aie.end
    }
    aie.core(%t64) {
      %0, %1, %2 = aie.objectfifo.acquire @ooo_full(Consume, 3) : memref<16xi32>, memref<16xi32>, memref<16xi32>
      aie.objectfifo.release @ooo_full(Consume, 3)
      aie.end
    }
    aie.core(%t52) {
      %0 = aie.objectfifo.acquire @shared(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @shared(Produce, 1)
      aie.end
    }
    aie.core(%t53) {
      %0 = aie.objectfifo.acquire @shared(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @shared(Consume, 1)
      aie.end
    }
  }
}
