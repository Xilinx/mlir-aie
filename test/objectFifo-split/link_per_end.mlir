//===- link_per_end.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s

// A link's pool keeps its owner's depth on the link's tile, per end or single;
// another participant's depth there is ignored, however it is given.

// A join's output owns the pool, at its 2; an input's 4 on the memtile is
// ignored.
// CHECK-LABEL: module @join_input
// CHECK: aie.objectfifo.pool @out__pool(%{{.*}}) {depth = 2 : i32
module @join_input {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @in0(%a, {%mem}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%b, {%mem}, [2, 4]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@in0, @in1] -> [@out] ([0, 16] [])
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @in0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Produce, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @in1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Produce, 1)
      aie.end
    }
  }
}

// -----

// A distribute's input owns the pool, at its 2; of its three outputs, the
// third's 3 on the memtile is ignored, as the others' single depths are.
// CHECK-LABEL: module @distribute_outputs
// CHECK: aie.objectfifo.pool @in__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @o0__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @o2__cons__pool(%{{.*}}) {depth = 2 : i32
module @distribute_outputs {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    %c = aie.tile(0, 4)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<48xi32>>
    aie.objectfifo @o0(%mem, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o1(%mem, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o2(%mem, {%c}, [3, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in] -> [@o0, @o1, @o2] ([] [0, 16, 32])
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @o0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @o2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @o2(Consume, 1)
      aie.end
    }
  }
}

// -----

// A time dispatch's outputs take turns in its input's pool, at its 2.
// CHECK-LABEL: module @dispatch_output
// CHECK: aie.objectfifo.pool @in__cons__pool(%{{.*}}) {depth = 2 : i32
module @dispatch_output {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o0(%mem, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @o1(%mem, {%b}, [4, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in] -> [@o0, @o1] ([] []) {mode = #aie.link_mode<time>}
    aie.core(%a) {
      %0 = aie.objectfifo.acquire @o0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @o0(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %0 = aie.objectfifo.acquire @o1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @o1(Consume, 1)
      aie.end
    }
  }
}
