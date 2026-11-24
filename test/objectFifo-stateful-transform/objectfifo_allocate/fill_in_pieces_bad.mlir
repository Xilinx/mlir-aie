//===- fill_in_pieces_bad.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform %s

// An endpoint filling its pool's objects in pieces takes them one at a time.
// (A fifo whose producer core takes several at once keeps its DMAs, so only an
// endpoint written by hand reaches the lowering this way.)

module @two_pieces_at_once {
  aie.device(npu2_1col) {
    %p = aie.tile(0, 2)
    %c = aie.tile(0, 3)
    aie.objectfifo.pool @f__pool(%p) {depth = 2 : i32, fifoName = "f"} : memref<8xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 8 : i32}
    }
    aie.objectfifo.core_endpoint @f__prod(%p) fills @f__pool {parts = 4 : i64}
    aie.objectfifo.core_endpoint @f__cons(%c) drains @f__pool
    aie.core(%p) {
      // expected-error@+1 {{acquires 2 objects of a fifo whose producer fills its consumer's objects in pieces, one at a time}}
      %0:2 = aie.objectfifo.acquire @f__prod (2) : memref<2xi32>, memref<2xi32>
      // expected-error@+1 {{releases 2 objects of a fifo whose producer fills its consumer's objects in pieces, one at a time}}
      aie.objectfifo.release @f__prod (2)
      aie.end
    }
    aie.core(%c) {
      %0 = aie.objectfifo.acquire @f__cons (1) : memref<8xi32>
      aie.objectfifo.release @f__cons (1)
      aie.end
    }
  }
}

// -----

// Only a filler fills in pieces.

module @a_drainer_in_pieces {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<8xi32> {
      aie.objectfifo.segment @s {offset = 0 : i32, size = 8 : i32}
    }
    // expected-error@+1 {{takes `parts` only as a filler with no core_push}}
    aie.objectfifo.core_endpoint @r(%t) drains @p {parts = 4 : i64}
  }
}

// -----

// The pieces divide the run.

module @pieces_that_do_not_divide {
  aie.device(npu2_1col) {
    %t = aie.tile(0, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<8xi32> {
      aie.objectfifo.segment @s {offset = 0 : i32, size = 8 : i32}
    }
    // expected-error@+1 {{fills its run of 8 elements in 3 pieces}}
    aie.objectfifo.core_endpoint @w(%t) fills @p {parts = 3 : i64}
  }
}

// -----

// Binary locks (AIE1) cannot wait out the pieces.

module @pieces_under_binary_locks {
  aie.device(xcvc1902) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<8xi32> {
      aie.objectfifo.segment @s {offset = 0 : i32, size = 8 : i32}
    }
    // expected-error@+1 {{fills in pieces, which only counting locks hold}}
    aie.objectfifo.core_endpoint @w(%t) fills @p {parts = 4 : i64}
  }
}
