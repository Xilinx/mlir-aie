// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An overlay has already added tiles to the caller. Cloned callee locks must
// remain after the existing tile, including when several callees reuse it.
// RUN: aie-opt %s --aie-materialize-runtime-sequences --verify-each | FileCheck %s
// CHECK-LABEL: aie.device(npu3_1col) {
// CHECK: %[[T:.*]] = aie.tile(0, 2)
// CHECK-DAG: aie.lock(%[[T]], 0)
// CHECK-DAG: aie.lock(%[[T]], 1)
// CHECK: aie.runtime_sequence
module {
  aie.device(npu3_1col) @main {
    %t = aie.tile(0, 2)
    aie.runtime_sequence @sequence() {
      aiex.configure @a { "aiex.run"() {runtime_sequence_symbol = @run} : () -> () }
      aiex.configure @b { "aiex.run"() {runtime_sequence_symbol = @run} : () -> () }
    }
  }
  aie.device(npu3_1col) @a {
    %t = aie.tile(0, 2)
    %lock = aie.lock(%t, 0) {init = 0 : i32}
    aie.runtime_sequence @run() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%lock, %one)
    }
  }
  aie.device(npu3_1col) @b {
    %t = aie.tile(0, 2)
    %lock = aie.lock(%t, 1) {init = 0 : i32}
    aie.runtime_sequence @run() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%lock, %one)
    }
  }
}
