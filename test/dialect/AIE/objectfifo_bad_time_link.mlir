//===- objectfifo_bad_time_link.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics %s

module {
  aie.device(npu2) {
    %s = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @in(%s, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%m, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a time link takes turns, so it needs several inputs or several outputs}}
    aie.objectfifo.link [@in] -> [@out] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %m = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @x(%a, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%b, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @p(%m, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @q(%m, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a time link merges or dispatches, not both}}
    aie.objectfifo.link [@x, @y] -> [@p, @q] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %m = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @x(%a, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%b, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%m, {%a}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    // expected-error@+1 {{a time link moves whole objects and takes no offsets}}
    aie.objectfifo.link [@x, @y] -> [@out] ([0, 16] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %m = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @x(%a, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%b, {%m}, 2 : i32) : !aie.objectfifo<memref<8xi32>>
    aie.objectfifo @out(%m, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a time link's participants carry one object type, but 'y' carries '!aie.objectfifo<memref<8xi32>>' and 'x' carries '!aie.objectfifo<memref<16xi32>>'}}
    aie.objectfifo.link [@x, @y] -> [@out] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %s = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @in(%s, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_a(%m, {%a, %b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_b(%m, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{each turn of a dispatch reaches one consumer, but 'to_a' has 2}}
    aie.objectfifo.link [@in] -> [@to_a, @to_b] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %m = aie.tile(0, 1)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @x(%a, {%m}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<pkt_id = 1>>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%b, {%m}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<pkt_id = 2>>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%m, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a merge is one route with one header, but its inputs pin different ones}}
    aie.objectfifo.link [@x, @y] -> [@out] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

module {
  aie.device(npu2) {
    %s = aie.tile(0, 0)
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.objectfifo @x(%a, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%b, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%s, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a time link holds its objects on the link point, which a shim tile has no memory for}}
    aie.objectfifo.link [@x, @y] -> [@out] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// A dispatch's outputs take turns through one draining end, which walks one
// layout for all of them.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_a(%m dimensionsToStream [<size = 4, stride = 1>, <size = 4, stride = 4>], {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_b(%m, {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a dispatch's outputs take turns through one draining end, which walks one layout, but 'to_b' streams with other dimensionsToStream}}
    aie.objectfifo.link [@in] -> [@to_a, @to_b] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// A merge's inputs take turns through one filling end, which walks one
// layout for all of them.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @a(%s0, {%m dimensionsFromStream [<size = 4, stride = 1>, <size = 4, stride = 4>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%s1, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ab(%m, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a merge's inputs take turns through one filling end, which walks one layout, but 'b' streams with other dimensionsFromStream}}
    aie.objectfifo.link [@a, @b] -> [@ab] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// Each turn moves a whole object, so the outputs' one walk covers it.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @in(%s0, {%m}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_a(%m dimensionsToStream [<size = 2, stride = 4>, <size = 4, stride = 1>], {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_b(%m dimensionsToStream [<size = 2, stride = 4>, <size = 4, stride = 1>], {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{@to_a's walk covers 8 elements, but each transfer moves a whole 16-element object}}
    aie.objectfifo.link [@in] -> [@to_a, @to_b] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// And the inputs' one walk covers each object a merge receives.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @a(%s0, {%m dimensionsFromStream [<size = 2, stride = 4>, <size = 4, stride = 1>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%s1, {%m dimensionsFromStream [<size = 2, stride = 4>, <size = 4, stride = 1>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @ab(%m, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{@a's walk covers 8 elements, but each transfer moves a whole 16-element object}}
    aie.objectfifo.link [@a, @b] -> [@ab] ([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// A merge input's producer sends into the merge's one fan-in route, which
// cannot also feed another link reading it.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    aie.objectfifo @x(%s0, {%m dimensionsFromStream [<size = 4, stride = 4>, <size = 4, stride = 1>], %m dimensionsFromStream [<size = 4, stride = 1>, <size = 4, stride = 4>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @x_fwd(%m, {%s0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@x] -> [@x_fwd] ([] [])
    aie.objectfifo @y(%s1, {%m dimensionsFromStream [<size = 4, stride = 1>, <size = 4, stride = 4>]}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @xy(%m, {%s1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    // expected-error@+1 {{a merge's inputs each reach it alone, over its one fan-in route, but 'x' has 2 consumers}}
    aie.objectfifo.link [@x, @y] -> [@xy] ([] []) {mode = #aie.link_mode<time>}
  }
}
