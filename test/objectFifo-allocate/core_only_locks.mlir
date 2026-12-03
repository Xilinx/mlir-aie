//===- core_only_locks.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A lock only its core and the runtime sequence use takes its own tile while
// it has room, else any declared tile its core reaches, as a pair only cores
// use does. 14 pinned locks and the fill's pair leave (0, 2) none for the
// barrier, which allocation moves to (0, 3).

// CHECK-LABEL: module @barrier_homed
// CHECK-DAG:   %[[T02:.*]] = aie.tile(0, 2)
// CHECK-DAG:   %[[T03:.*]] = aie.tile(0, 3)
// CHECK-DAG:   %[[B:.*]] = aie.lock(%[[T03]]){{$}}
// CHECK:       aie.core(%[[T02]])
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B]],

module @barrier_homed {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %pinned0 = aie.lock(%t02, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%t02, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%t02, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%t02, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%t02, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%t02, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%t02, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%t02, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%t02, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%t02, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%t02, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%t02, 11) {sym_name = "pinned11"}
    %pinned12 = aie.lock(%t02, 12) {sym_name = "pinned12"}
    %pinned13 = aie.lock(%t02, 13) {sym_name = "pinned13"}
    %b = aie.lock(%t02)
    aie.objectfifo @in(%s, {%t02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b, %one)
    }
  }
}

// -----

// With one lock fewer pinned, the barrier keeps its own tile.

// CHECK-LABEL: module @barrier_with_room
// CHECK:       %[[B:.*]] = aie.lock(%tile_0_2){{$}}
// CHECK-NOT:   aie.lock(%tile_0_3
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,

module @barrier_with_room {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %pinned0 = aie.lock(%t02, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%t02, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%t02, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%t02, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%t02, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%t02, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%t02, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%t02, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%t02, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%t02, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%t02, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%t02, 11) {sym_name = "pinned11"}
    %pinned12 = aie.lock(%t02, 12) {sym_name = "pinned12"}
    %b = aie.lock(%t02)
    aie.objectfifo @in(%s, {%t02}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t02) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b, %one)
    }
  }
}
