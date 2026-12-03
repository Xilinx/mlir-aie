//===- core_only_locks_reach.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A core-only lock stays on its tile only when the locks that cannot move
// leave it room, and a pool every user reaches on one tile only cannot move.
// The core at (1, 2) holds 12 pinned locks and a fill's pair, and shares a
// fifo in place with the core east of it at (2, 2), which reaches (1, 2) but
// not (1, 3): that pair can only take (1, 2), filling it, so the barrier
// takes (1, 3).

// CHECK-LABEL: module @shared_pair_fills_home
// CHECK-DAG:   %[[T12:.*]] = aie.tile(1, 2)
// CHECK-DAG:   %[[T13:.*]] = aie.tile(1, 3)
// CHECK-DAG:   %[[B:.*]] = aie.lock(%[[T13]]){{$}}
// CHECK-DAG:   aie.lock(%[[T12]]) {init = 2 : i32, sym_name = "pass__prodlock0"}
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B]],
module @shared_pair_fills_home {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t12 = aie.tile(1, 2)
    %t13 = aie.tile(1, 3)
    %t22 = aie.tile(2, 2)
    %pinned0 = aie.lock(%t12, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%t12, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%t12, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%t12, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%t12, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%t12, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%t12, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%t12, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%t12, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%t12, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%t12, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%t12, 11) {sym_name = "pinned11"}
    %b = aie.lock(%t12)
    %rtp = aie.buffer(%t12) {sym_name = "rtp"} : memref<4xi32>
    aie.objectfifo @in(%s, {%t12}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @pass(%t12, {%t22}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %v = memref.load %rtp[%c0] : memref<4xi32>
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      %p = aie.objectfifo.acquire @pass(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @pass(Produce, 1)
      aie.end
    }
    aie.core(%t22) {
      %p = aie.objectfifo.acquire @pass(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @pass(Consume, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      %c7 = arith.constant 7 : i32
      aiex.npu.rtp_write(@rtp, 0, %c7) : i32
      aiex.set_lock(%b, %one)
    }
  }
}

// -----

// Room the locks that cannot move leave is not enough when a pool that could
// move has nowhere else to go. The core's own fifo could take (1, 3), but
// (1, 3) has one lock free, so with the barrier kept on (1, 2) the pair fits
// nowhere; the barrier then takes (1, 3) and the pair (1, 2).

// CHECK-LABEL: module @movable_pair_has_no_other_room
// CHECK-DAG:   %[[T12:.*]] = aie.tile(1, 2)
// CHECK-DAG:   %[[T13:.*]] = aie.tile(1, 3)
// CHECK-DAG:   %[[B:.*]] = aie.lock(%[[T13]]){{$}}
// CHECK-DAG:   aie.lock(%[[T12]]) {init = 2 : i32, sym_name = "self__prodlock0"}
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B]],
module @movable_pair_has_no_other_room {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t12 = aie.tile(1, 2)
    %t13 = aie.tile(1, 3)
    %pinned0 = aie.lock(%t12, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%t12, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%t12, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%t12, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%t12, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%t12, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%t12, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%t12, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%t12, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%t12, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%t12, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%t12, 11) {sym_name = "pinned11"}
    %north0 = aie.lock(%t13, 0) {sym_name = "north0"}
    %north1 = aie.lock(%t13, 1) {sym_name = "north1"}
    %north2 = aie.lock(%t13, 2) {sym_name = "north2"}
    %north3 = aie.lock(%t13, 3) {sym_name = "north3"}
    %north4 = aie.lock(%t13, 4) {sym_name = "north4"}
    %north5 = aie.lock(%t13, 5) {sym_name = "north5"}
    %north6 = aie.lock(%t13, 6) {sym_name = "north6"}
    %north7 = aie.lock(%t13, 7) {sym_name = "north7"}
    %north8 = aie.lock(%t13, 8) {sym_name = "north8"}
    %north9 = aie.lock(%t13, 9) {sym_name = "north9"}
    %north10 = aie.lock(%t13, 10) {sym_name = "north10"}
    %north11 = aie.lock(%t13, 11) {sym_name = "north11"}
    %north12 = aie.lock(%t13, 12) {sym_name = "north12"}
    %north13 = aie.lock(%t13, 13) {sym_name = "north13"}
    %north14 = aie.lock(%t13, 14) {sym_name = "north14"}
    %b = aie.lock(%t12)
    %rtp = aie.buffer(%t12) {sym_name = "rtp"} : memref<4xi32>
    aie.objectfifo @in(%s, {%t12}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @self(%t12, {%t12}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %v = memref.load %rtp[%c0] : memref<4xi32>
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      %p = aie.objectfifo.acquire @self(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @self(Produce, 1)
      %c = aie.objectfifo.acquire @self(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @self(Consume, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      %c7 = arith.constant 7 : i32
      aiex.npu.rtp_write(@rtp, 0, %c7) : i32
      aiex.set_lock(%b, %one)
    }
  }
}
