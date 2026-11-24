//===- resident_errors.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics %s

module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %held = aie.buffer(%mem) {resident = @w} : memref<16xi32>
    // expected-error@+1 {{`resident` and `init_values` both fill the producer's objects}}
    aie.objectfifo @f(%mem, {%core}, 1 : i32) {resident = @w} : !aie.objectfifo<memref<16xi32>> = [dense<1> : memref<16xi32>]
  }
}

// -----

module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %held = aie.buffer(%mem) {resident = @w} : memref<16xi32>
    // expected-error@+1 {{a resident fifo's producer keeps one object}}
    aie.objectfifo @f(%mem, {%core}, 2 : i32) {resident = @w} : !aie.objectfifo<memref<16xi32>>
  }
}

// -----

module {
  memref.global "private" @w : memref<32xi32>
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{`resident` @w's type 'memref<32xi32>' does not match the fifo's objects}}
    aie.objectfifo @f(%mem, {%core}, 1 : i32) {resident = @w} : !aie.objectfifo<memref<16xi32>>
  }
}

// -----

module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %other = aie.tile(1, 1)
    %core = aie.tile(0, 2)
    %held = aie.buffer(%other) {resident = @w} : memref<16xi32>
    // expected-error@+1 {{`resident` needs a buffer resident for @w on the producer's tile}}
    aie.objectfifo @f(%mem, {%core}, 1 : i32) {resident = @w} : !aie.objectfifo<memref<16xi32>>
  }
}

// -----

module {
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{`resident` names no memref.global @w at module scope}}
    aie.objectfifo @f(%mem, {%core}, 1 : i32) {resident = @w} : !aie.objectfifo<memref<16xi32>>
  }
}
