//===- test_sa_placed_only_locks.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=1' --aie-objectfifo-split --aie-objectfifo-allocate %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=2' --aie-objectfifo-split --aie-objectfifo-allocate %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectfifo-split --aie-objectfifo-allocate %s | FileCheck %s

// A device of placed tiles only, whose core's fifos in its own memory take
// more locks than its tile has: the pairs only the core uses go to a free
// neighbour in its column, which placement declares, under SA as under the
// sequential placer. SA placed these as given and allocation failed
// ("could not place locks within tile lock capacity").
// CHECK-LABEL: module @top_row
// CHECK: aie.tile(1, 4)
module @top_row {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t = aie.tile(1, 5)
    aie.objectfifo @in0(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own0(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own1(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own2(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own3(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own4(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a0 = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Consume, 1)
      %b0 = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out0(Produce, 1)
      %a1 = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Consume, 1)
      %b1 = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out1(Produce, 1)
      %p0 = aie.objectfifo.acquire @own0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Produce, 1)
      %c0 = aie.objectfifo.acquire @own0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Consume, 1)
      %p1 = aie.objectfifo.acquire @own1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Produce, 1)
      %c1 = aie.objectfifo.acquire @own1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Consume, 1)
      %p2 = aie.objectfifo.acquire @own2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Produce, 1)
      %c2 = aie.objectfifo.acquire @own2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Consume, 1)
      %p3 = aie.objectfifo.acquire @own3(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Produce, 1)
      %c3 = aie.objectfifo.acquire @own3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Consume, 1)
      %p4 = aie.objectfifo.acquire @own4(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Produce, 1)
      %c4 = aie.objectfifo.acquire @own4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Consume, 1)
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @edge_col7
// CHECK: aie.tile(7, 3)
module @edge_col7 {
  aie.device(npu2) {
    %s = aie.tile(7, 0)
    %t = aie.tile(7, 2)
    aie.objectfifo @in0(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own0(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own1(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own2(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own3(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own4(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a0 = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Consume, 1)
      %b0 = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out0(Produce, 1)
      %a1 = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Consume, 1)
      %b1 = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out1(Produce, 1)
      %p0 = aie.objectfifo.acquire @own0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Produce, 1)
      %c0 = aie.objectfifo.acquire @own0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Consume, 1)
      %p1 = aie.objectfifo.acquire @own1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Produce, 1)
      %c1 = aie.objectfifo.acquire @own1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Consume, 1)
      %p2 = aie.objectfifo.acquire @own2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Produce, 1)
      %c2 = aie.objectfifo.acquire @own2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Consume, 1)
      %p3 = aie.objectfifo.acquire @own3(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Produce, 1)
      %c3 = aie.objectfifo.acquire @own3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Consume, 1)
      %p4 = aie.objectfifo.acquire @own4(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Produce, 1)
      %c4 = aie.objectfifo.acquire @own4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Consume, 1)
      aie.end
    }
  }
}
