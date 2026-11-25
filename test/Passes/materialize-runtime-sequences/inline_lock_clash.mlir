//===- inline_lock_clash.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --aie-materialize-runtime-sequences %s -o /dev/null

// The caller locks id 6 of tile (0, 2) itself, and a run would clone the
// callee's lock 6 on that tile beside it: two locks, two initial values, in
// the caller's array. Refused by name before anything is inlined.

module {
  aie.device(npu2_1col) @design {
    %t02 = aie.tile(0, 2)
    // expected-note@+1 {{the lock it clones}}
    %l = aie.lock(%t02, 6) {init = 0 : i32, sym_name = "gate"}
    aie.runtime_sequence @run(%in : memref<16xi32>) {
      %one = arith.constant 1 : i32
      aiex.set_lock(%l, %one)
    }
  }
  aie.device(npu2_1col) @main {
    %t03 = aie.tile(0, 3)
    %t02 = aie.tile(0, 2)
    // expected-note@+1 {{the caller's lock}}
    %l2 = aie.lock(%t02, 6) {init = 1 : i32, sym_name = "own"}
    aie.runtime_sequence @sequence(%in : memref<16xi32>) {
      aiex.configure @design {
        // expected-error@+1 {{clones lock @gate (id 6) onto tile (0, 2), where the caller holds its own lock @own with that id}}
        aiex.run @run(%in) : (memref<16xi32>)
        aiex.run @run(%in) : (memref<16xi32>)
      }
    }
  }
}
