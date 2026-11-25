//===- bad_reserve_bd_ids.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A reservation names a tile, each id once, and only ids its BD table has;
// a release closes the nearest open reservation of the same tile and ids
// before it, as brackets nest.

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

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @released_unreserved() {
      aiex.reserve_bd_ids(%shim) [0, 1]
      // expected-error @+1 {{releases buffer descriptor ids no open aiex.reserve_bd_ids of this tile before it in its block reserves}}
      aiex.release_bd_ids(%shim) [0]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @released_twice() {
      aiex.reserve_bd_ids(%shim) [0, 1]
      aiex.reserve_bd_ids(%shim) [0, 1]
      aiex.release_bd_ids(%shim) [0, 1]
      aiex.release_bd_ids(%shim) [0, 1]
      // expected-error @+1 {{releases buffer descriptor ids no open aiex.reserve_bd_ids}}
      aiex.release_bd_ids(%shim) [0, 1]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @released_not_a_tile() {
      %c0 = arith.constant 0 : index
      aiex.reserve_bd_ids(%shim) [0, 1]
      // expected-error @+1 {{releases buffer descriptor ids of a value that is no tile}}
      aiex.release_bd_ids(%c0) [0, 1]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @reserved_not_a_tile() {
      %c0 = arith.constant 0 : index
      // expected-error @+1 {{reserves buffer descriptor ids of a value that is no tile}}
      aiex.reserve_bd_ids(%c0) [0, 1]
      aiex.release_bd_ids(%shim) [0, 1]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @released_a_block_argument() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      aiex.reserve_bd_ids(%shim) [0, 1]
      scf.for %i = %c0 to %c1 step %c1 {
        // expected-error @+1 {{releases buffer descriptor ids of a value that is no tile}}
        aiex.release_bd_ids(%i) [0, 1]
      }
    }
  }
}
