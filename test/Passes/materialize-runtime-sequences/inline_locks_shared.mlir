//===- inline_locks_shared.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --split-input-file %s | FileCheck %s

// A lock is its tile and id. Two callees that each name lock 6 of tile (0, 2)
// share one lock in the caller, whatever their initial values: each callee's
// PDI sets its own.

// CHECK-LABEL: aie.device(npu2_1col) {
// CHECK:       %[[TILE:.*]] = aie.tile(0, 2)
// CHECK:       %[[LOCK:.*]] = aie.lock(%[[TILE]], 6) {init = {{0|3}} : i32, sym_name = "gate_{{a|b}}"}
// CHECK-NOT:   aie.lock
// CHECK:       aiex.npu.load_pdi {device_ref = @a}
// CHECK-NEXT:  aiex.set_lock(%[[LOCK]], %{{.*}})
// CHECK-NEXT:  aiex.npu.load_pdi {device_ref = @b}
// CHECK-NEXT:  aiex.set_lock(%[[LOCK]], %{{.*}})
module {
  aie.device(npu2_1col) @a {
    %t02 = aie.tile(0, 2)
    %l = aie.lock(%t02, 6) {init = 0 : i32, sym_name = "gate_a"}
    aie.runtime_sequence @run(%in : memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%l, %one)
    }
  }
  aie.device(npu2_1col) @b {
    %t02 = aie.tile(0, 2)
    %l = aie.lock(%t02, 6) {init = 3 : i32, sym_name = "gate_b"}
    aie.runtime_sequence @run(%in : memref<16xi32>) {
      %two = arith.constant 2 : i32
      aiex.set_lock(%l, %two)
    }
  }
  aie.device(npu2_1col) @main {
    %t03 = aie.tile(0, 3)
    aie.runtime_sequence @sequence(%in : memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run(%in) : (memref<16xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%in) : (memref<16xi32>)
      }
    }
  }
}

// -----

// A run of a sequence in the caller's own device names the caller's lock: it
// is used as it is, with nothing cloned.

// CHECK-LABEL: aie.device(npu2_1col) {
// CHECK:       %[[TILE:.*]] = aie.tile(0, 2)
// CHECK:       %[[LOCK:.*]] = aie.lock(%[[TILE]], 6) {init = 1 : i32, sym_name = "gate"}
// CHECK-NOT:   aie.lock
// CHECK:       aie.runtime_sequence(
// CHECK:       aiex.set_lock(%[[LOCK]], %{{.*}})
module {
  aie.device(npu2_1col) @main {
    %t02 = aie.tile(0, 2)
    %l = aie.lock(%t02, 6) {init = 1 : i32, sym_name = "gate"}
    aie.runtime_sequence @inner(%in : memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%l, %one)
    }
    aie.runtime_sequence @sequence(%in : memref<16xi32>) {
      aiex.configure @main {
        aiex.run @inner(%in) : (memref<16xi32>)
      }
    }
  }
}
