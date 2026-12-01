//===- test_sa_lock_core_only.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-seed=1" --aie-objectFifo-stateful-transform %s | FileCheck %s

// A lock only its core and the runtime sequence use is an input lock group
// of one, not a lock fixed to its tile. 11 pinned locks and a fill's and a
// drain's pairs leave the core at (0, 2) one lock: the annealing placer takes
// the free (0, 3) for its second barrier, which aie-place-tiles declares and
// allocation moves it to.

// CHECK-LABEL: module @sa_barriers
// CHECK-DAG:   %[[T02:.*]] = aie.tile(0, 2)
// CHECK-DAG:   %[[T03:.*]] = aie.tile(0, 3)
// CHECK-DAG:   %[[B0:.*]] = aie.lock(%[[T02]]){{$}}
// CHECK-DAG:   %[[B1:.*]] = aie.lock(%[[T03]]){{$}}
// CHECK:       aie.core(%[[T02]])
// CHECK:       aie.use_lock(%[[B0]], AcquireGreaterEqual,
// CHECK:       aie.use_lock(%[[B1]], AcquireGreaterEqual,

module @sa_barriers {
  aie.device(npu2_1col) {
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(0, 2)
    %pinned0 = aie.lock(%c, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%c, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%c, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%c, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%c, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%c, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%c, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%c, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%c, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%c, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%c, 10) {sym_name = "pinned10"}
    %b0 = aie.lock(%c)
    %b1 = aie.lock(%c)
    aie.objectfifo @in(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b0, AcquireGreaterEqual, %one)
      aie.use_lock(%b1, AcquireGreaterEqual, %one)
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b0, %one)
      aiex.set_lock(%b1, %one)
    }
  }
}

// -----

// A pool every user reaches on one tile only cannot move, so the annealing
// placer counts it before keeping a core-only lock home. The core pinned at
// (1, 2) holds 12 pinned locks and a fill's pair, and shares a fifo in place
// with the core pinned east of it, which reaches (1, 2) but not (1, 3): that
// pair fills (1, 2), so the barrier is homed north, on the free (1, 3) that
// aie-place-tiles declares.

// CHECK-LABEL: module @sa_shared_pair
// CHECK-DAG:   %[[T12:.*]] = aie.tile(1, 2)
// CHECK-DAG:   %[[T13:.*]] = aie.tile(1, 3)
// CHECK-DAG:   %[[B:.*]] = aie.lock(%[[T13]]){{$}}
// CHECK-DAG:   aie.lock(%[[T12]]) {init = 2 : i32, sym_name = "pass__prodlock0"}
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B]],

module @sa_shared_pair {
  aie.device(npu2) {
    %s = aie.logical_tile<ShimNOCTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(1, 2)
    %e = aie.logical_tile<CoreTile>(2, 2)
    %pinned0 = aie.lock(%c, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%c, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%c, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%c, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%c, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%c, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%c, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%c, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%c, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%c, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%c, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%c, 11) {sym_name = "pinned11"}
    %b = aie.lock(%c)
    aie.objectfifo @in(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @pass(%c, {%e}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      %p = aie.objectfifo.acquire @pass(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @pass(Produce, 1)
      aie.end
    }
    aie.core(%e) {
      %p = aie.objectfifo.acquire @pass(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @pass(Consume, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b, %one)
    }
  }
}
