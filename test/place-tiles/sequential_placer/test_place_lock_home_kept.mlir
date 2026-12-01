//===- test_place_lock_home_kept.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles %s | FileCheck %s --check-prefix=PLACED
// RUN: aie-opt --aie-place-tiles --canonicalize --aie-objectFifo-stateful-transform %s | FileCheck %s

// Placement counts the core's second barrier on the free (0, 3) and declares
// it, and keeps the position on the device: aiecc runs passes between
// placement and allocation (convert-vector-to-aievec canonicalizes) that drop
// the unused tile op, after which allocation found no room for the barrier
// ("could not place locks within tile lock capacity"). Allocation declares
// the kept positions again and consumes the attribute.

// PLACED:      aie.tile(0, 3)
// PLACED:      {aie.lock_homes = array<i32: 0, 3>}

// CHECK-DAG:   %[[T02:.*]] = aie.tile(0, 2)
// CHECK-DAG:   %[[T03:.*]] = aie.tile(0, 3)
// CHECK-DAG:   %[[B0:.*]] = aie.lock(%[[T02]]){{$}}
// CHECK-DAG:   %[[B1:.*]] = aie.lock(%[[T03]]){{$}}
// CHECK:       aie.core(%[[T02]])
// CHECK-NOT:   aie.lock_homes
module @barriers {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %c = aie.logical_tile<CoreTile>(?, ?)
    %k0 = aie.lock(%c, 0) {sym_name = "pinned0"}
    %k1 = aie.lock(%c, 1) {sym_name = "pinned1"}
    %k2 = aie.lock(%c, 2) {sym_name = "pinned2"}
    %k3 = aie.lock(%c, 3) {sym_name = "pinned3"}
    %k4 = aie.lock(%c, 4) {sym_name = "pinned4"}
    %k5 = aie.lock(%c, 5) {sym_name = "pinned5"}
    %k6 = aie.lock(%c, 6) {sym_name = "pinned6"}
    %k7 = aie.lock(%c, 7) {sym_name = "pinned7"}
    %k8 = aie.lock(%c, 8) {sym_name = "pinned8"}
    %k9 = aie.lock(%c, 9) {sym_name = "pinned9"}
    %k10 = aie.lock(%c, 10) {sym_name = "pinned10"}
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
