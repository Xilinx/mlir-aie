//===- bad_reserve_bd_ids.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A reservation names a tile, each id once, and only ids its BD table has.

// RUN: aie-opt --verify-diagnostics --split-input-file %s

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @twice() {
      // expected-error @+1 {{reserves buffer descriptor id 3 twice}}
      aiex.reserve_bd_ids(%shim) [3, 3]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @past_the_table() {
      // expected-error @+1 {{reserves buffer descriptor id 16, past the 16 of tile (0, 0)}}
      aiex.reserve_bd_ids(%shim) [15, 16]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    aie.runtime_sequence @not_a_tile() {
      %c0 = arith.constant 0 : index
      // expected-error @+1 {{reserves buffer descriptor ids of a value that is no tile}}
      aiex.reserve_bd_ids(%c0) [0]
    }
  }
}
