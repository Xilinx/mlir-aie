//===- discontiguous_segments_rejected.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A core sees one memref, so the segments an endpoint selects have to be a
// single run of the object.

// RUN: aie-opt --verify-diagnostics -split-input-file %s

module {
  aie.device(xcve2302) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<48xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
      aie.objectfifo.segment @s1 {offset = 16 : i32, size = 16 : i32}
      aie.objectfifo.segment @s2 {offset = 32 : i32, size = 16 : i32}
    }
    // expected-error@+1 {{a core endpoint's segments must be contiguous}}
    aie.objectfifo.core_endpoint @ends(%t) fills @p {segments = [@s0, @s2]}
  }
}

// -----

// A run of segments in the middle of an object is fine.

module {
  aie.device(xcve2302) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<48xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
      aie.objectfifo.segment @s1 {offset = 16 : i32, size = 16 : i32}
      aie.objectfifo.segment @s2 {offset = 32 : i32, size = 16 : i32}
    }
    aie.objectfifo.core_endpoint @middle(%t) fills @p {segments = [@s1, @s2]}
  }
}

// -----

// After readers' whole-object segments, a selection's pieces still run in
// order: a filler naming the second piece before the first is refused.

module {
  aie.device(xcve2302) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<32xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 32 : i32}
      aie.objectfifo.segment @s1 {offset = 0 : i32, size = 16 : i32}
      aie.objectfifo.segment @s2 {offset = 16 : i32, size = 16 : i32}
    }
    // expected-error@+1 {{segments must be named in increasing offset order}}
    aie.objectfifo.core_endpoint @swapped(%t) fills @p {segments = [@s0, @s2, @s1]}
  }
}

// -----

// Nor may they skip one.

module {
  aie.device(xcve2302) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<48xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 48 : i32}
      aie.objectfifo.segment @s1 {offset = 0 : i32, size = 16 : i32}
      aie.objectfifo.segment @s2 {offset = 16 : i32, size = 16 : i32}
      aie.objectfifo.segment @s3 {offset = 32 : i32, size = 16 : i32}
    }
    // expected-error@+1 {{a core endpoint's segments must be contiguous}}
    aie.objectfifo.core_endpoint @gap(%t) fills @p {segments = [@s0, @s1, @s3]}
  }
}

// -----

// A reader's whole-object segment with the pieces after it is one run.

module {
  aie.device(xcve2302) {
    %t = aie.tile(1, 2)
    aie.objectfifo.pool @p(%t) {depth = 2 : i32} : memref<32xi32> {
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 32 : i32}
      aie.objectfifo.segment @s1 {offset = 0 : i32, size = 16 : i32}
      aie.objectfifo.segment @s2 {offset = 16 : i32, size = 16 : i32}
    }
    aie.objectfifo.core_endpoint @all(%t) fills @p {segments = [@s0, @s1, @s2]}
  }
}
