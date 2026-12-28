//===- bank_pinned_global_invalid.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=2 tilerow=2" --split-input-file --verify-diagnostics %s

// An npu2 core tile has banks 0 to 3.
module {
  aie.device(npu2) {
    // expected-error @+1 {{'memref.global' op with aie.mem_bank must be a constant with an initial value, a static shape, an identity layout and integer or float elements, and name one of the core's 4 banks}}
    memref.global "private" constant @tab : memref<16xi32> = dense<1> {aie.mem_bank = 4 : i32}
    %t = aie.tile(2, 2)
    %b = aie.buffer(%t) {sym_name = "obuf"} : memref<16xi32>
    %c = aie.core(%t) {
      %z = arith.constant 0 : index
      %g = memref.get_global @tab : memref<16xi32>
      %v = vector.load %g[%z] : memref<16xi32>, vector<16xi32>
      vector.store %v, %b[%z] : memref<16xi32>, vector<16xi32>
      aie.end
    }
  }
}

// -----

// index has no fixed width in an LLVM global.
module {
  aie.device(npu2) {
    // expected-error @+1 {{'memref.global' op with aie.mem_bank must be a constant with an initial value, a static shape, an identity layout and integer or float elements, and name one of the core's 4 banks}}
    memref.global "private" constant @tab : memref<4xindex> = dense<1> {aie.mem_bank = 1 : i32}
    %t = aie.tile(2, 2)
    %b = aie.buffer(%t) {sym_name = "obuf"} : memref<4xindex>
    %c = aie.core(%t) {
      %z = arith.constant 0 : index
      %g = memref.get_global @tab : memref<4xindex>
      %v = memref.load %g[%z] : memref<4xindex>
      memref.store %v, %b[%z] : memref<4xindex>
      aie.end
    }
  }
}
