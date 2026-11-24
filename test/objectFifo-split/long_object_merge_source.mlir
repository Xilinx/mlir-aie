//===- long_object_merge_source.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --aie-objectfifo-split %s

// A merge's inputs share one packet route into its tile, whose arbiter may
// pass another input's packet between two of a chain's. An input's object
// past one BD's length (131071 words on an npu2 mem tile) would be such a
// chain, so the split refuses it rather than lower one BD past the length.

module {
  aie.device(npu2) {
    %shim = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %m2 = aie.tile(2, 1)
    // expected-error@+1 {{past one buffer descriptor's length on its tile, in one descriptor: it is one of several sources of a packet route}}
    aie.objectfifo @a(%m0, {%m1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>> = [dense<1.0> : memref<262144xbf16>]
    aie.objectfifo @b(%m2, {%m1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>> = [dense<2.0> : memref<262144xbf16>]
    aie.objectfifo @ab(%m1, {%shim}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@a, @b] -> [@ab]([] []) {mode = #aie.link_mode<time>}
  }
}
