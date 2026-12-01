//===- core_only_locks_column.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s

// A core-only lock is homed only on the core tile north of it: the runtime's
// set_lock then rides the control path of the rtp_write it guards, behind it,
// which nothing orders against another column's, nor a write landing south
// of it. The core at (1, 2) holds 14 pinned locks and a fill's pair; the only
// other tile in its reach the device declares is its west neighbour (0, 2),
// so its barrier stays and refuses.

// CHECK: :[[# @LINE + 5]]:{{[0-9]+}}: error: 'aie.tile' op could not place locks within tile lock capacity
module @barrier_west {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t02 = aie.tile(0, 2)
    %t12 = aie.tile(1, 2)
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
    %pinned12 = aie.lock(%t12, 12) {sym_name = "pinned12"}
    %pinned13 = aie.lock(%t12, 13) {sym_name = "pinned13"}
    %b = aie.lock(%t12)
    %rtp = aie.buffer(%t12) {sym_name = "rtp"} : memref<4xi32>
    aie.objectfifo @in(%s, {%t12}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %v = memref.load %rtp[%c0] : memref<4xi32>
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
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

// The same core at (1, 3) with only (1, 2), south of it, declared beside it:
// the barrier stays and refuses rather than take the south tile.

// CHECK: :[[# @LINE + 5]]:{{[0-9]+}}: error: 'aie.tile' op could not place locks within tile lock capacity
module @barrier_south {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t12 = aie.tile(1, 2)
    %t13 = aie.tile(1, 3)
    %pinned0 = aie.lock(%t13, 0) {sym_name = "pinned0"}
    %pinned1 = aie.lock(%t13, 1) {sym_name = "pinned1"}
    %pinned2 = aie.lock(%t13, 2) {sym_name = "pinned2"}
    %pinned3 = aie.lock(%t13, 3) {sym_name = "pinned3"}
    %pinned4 = aie.lock(%t13, 4) {sym_name = "pinned4"}
    %pinned5 = aie.lock(%t13, 5) {sym_name = "pinned5"}
    %pinned6 = aie.lock(%t13, 6) {sym_name = "pinned6"}
    %pinned7 = aie.lock(%t13, 7) {sym_name = "pinned7"}
    %pinned8 = aie.lock(%t13, 8) {sym_name = "pinned8"}
    %pinned9 = aie.lock(%t13, 9) {sym_name = "pinned9"}
    %pinned10 = aie.lock(%t13, 10) {sym_name = "pinned10"}
    %pinned11 = aie.lock(%t13, 11) {sym_name = "pinned11"}
    %pinned12 = aie.lock(%t13, 12) {sym_name = "pinned12"}
    %pinned13 = aie.lock(%t13, 13) {sym_name = "pinned13"}
    %b = aie.lock(%t13)
    %rtp = aie.buffer(%t13) {sym_name = "rtp"} : memref<4xi32>
    aie.objectfifo @in(%s, {%t13}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t13) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %v = memref.load %rtp[%c0] : memref<4xi32>
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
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

// The same core with (1, 3) north of it declared too: the barrier takes
// (1, 3), not the west (0, 2).

// CHECK-LABEL: module @barrier_north
// CHECK-DAG:   %[[T13:.*]] = aie.tile(1, 3)
// CHECK-DAG:   %[[B:.*]] = aie.lock(%[[T13]]){{$}}
// CHECK:       aie.use_lock(%[[B]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B]],
module @barrier_north {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t02 = aie.tile(0, 2)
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
    %pinned12 = aie.lock(%t12, 12) {sym_name = "pinned12"}
    %pinned13 = aie.lock(%t12, 13) {sym_name = "pinned13"}
    %b = aie.lock(%t12)
    %rtp = aie.buffer(%t12) {sym_name = "rtp"} : memref<4xi32>
    aie.objectfifo @in(%s, {%t12}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t12) {
      %one = arith.constant 1 : i32
      %c0 = arith.constant 0 : index
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      %v = memref.load %rtp[%c0] : memref<4xi32>
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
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
