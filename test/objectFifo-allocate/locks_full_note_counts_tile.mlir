//===- locks_full_note_counts_tile.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s

// The core at (0, 3) reads eight mem tile fifos, whose 16 locks only its own
// DMA can hold, and fills four fifos the core at (0, 2) reads through shared
// memory. (0, 2) keeps two core-only locks of its own, so the plan with them
// kept fails, and the plan homing them fails too. The note gives (0, 3)'s
// whole lock count, not what the failed plans left of it.
// CHECK: error: 'aie.tile' op could not place locks within tile lock capacity
// CHECK: note: locks that cannot leave this tile: 16 of its 16 (0 pinned, 16 in pools only it can hold, such as its own DMA channels')
module {
  aie.device(npu2) {
    %m = aie.tile(0, 1)
    %c = aie.tile(0, 2)
    %d = aie.tile(0, 3)
    %l0 = aie.lock(%c)
    %l1 = aie.lock(%c)
    aie.objectfifo @c0(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @c1(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @c2(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @c3(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @c4(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @c5(%m, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d0(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d1(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d2(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d3(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d4(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d5(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d6(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @d7(%m, {%d}, 1 : i32) : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
    aie.objectfifo @s0(%d, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @s1(%d, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @s2(%d, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @s3(%d, {%c}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%l0, AcquireGreaterEqual, %one)
      aie.use_lock(%l1, Release, %one)
      %a0 = aie.objectfifo.acquire @c0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c0(Consume, 1)
      %a1 = aie.objectfifo.acquire @c1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c1(Consume, 1)
      %a2 = aie.objectfifo.acquire @c2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c2(Consume, 1)
      %a3 = aie.objectfifo.acquire @c3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c3(Consume, 1)
      %a4 = aie.objectfifo.acquire @c4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c4(Consume, 1)
      %a5 = aie.objectfifo.acquire @c5(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @c5(Consume, 1)
      %s0 = aie.objectfifo.acquire @s0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @s0(Consume, 1)
      %s1 = aie.objectfifo.acquire @s1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @s1(Consume, 1)
      %s2 = aie.objectfifo.acquire @s2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @s2(Consume, 1)
      %s3 = aie.objectfifo.acquire @s3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @s3(Consume, 1)
      aie.end
    }
    aie.core(%d) {
      %b0 = aie.objectfifo.acquire @d0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d0(Consume, 1)
      %b1 = aie.objectfifo.acquire @d1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d1(Consume, 1)
      %b2 = aie.objectfifo.acquire @d2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d2(Consume, 1)
      %b3 = aie.objectfifo.acquire @d3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d3(Consume, 1)
      %b4 = aie.objectfifo.acquire @d4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d4(Consume, 1)
      %b5 = aie.objectfifo.acquire @d5(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d5(Consume, 1)
      %b6 = aie.objectfifo.acquire @d6(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d6(Consume, 1)
      %b7 = aie.objectfifo.acquire @d7(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @d7(Consume, 1)
      %p0 = aie.objectfifo.acquire @s0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @s0(Produce, 1)
      %p1 = aie.objectfifo.acquire @s1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @s1(Produce, 1)
      %p2 = aie.objectfifo.acquire @s2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @s2(Produce, 1)
      %p3 = aie.objectfifo.acquire @s3(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @s3(Produce, 1)
      aie.end
    }
  }
}
