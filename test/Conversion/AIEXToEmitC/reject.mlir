//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aiex-to-emitc --verify-diagnostics

// A runtime (non-constant) register ADDRESS cannot be resolved statically: the
// address selects which hardware register and must fold in buffer/col/row at
// compile time. (Runtime data values are fine; only the address is rejected.)
// This matches the static binary emitter, which also requires a constant address.
module {
  aie.device(npu1_1col) {
    aie.runtime_sequence @seq_runtime_addr(%arg0: memref<8xi32>, %addr: i32, %val: i32) {
      // expected-error @+1 {{cannot convert a symbolic/unresolved write32 address to the C++ TXN target}}
      aiex.npu.write32(%addr, %val) : i32, i32
    }
  }
}

// -----

module {
  aie.device(npu2) {
    aie.runtime_sequence @seq_scratchpad(%arg0: memref<8xi32>) {
      // expected-error @+1 {{needs the scratchpad of a full-ELF context}}
      aiex.npu.create_scratchpad {size = 4 : ui32}
    }
  }
}

// -----

module {
  aie.device(npu2) {
    aie.runtime_sequence @seq_scratchpad_update(%arg0: memref<8xi32>) {
      // expected-error @+1 {{needs the scratchpad of a full-ELF context}}
      aiex.npu.update_from_scratchpad<mul> {address = 118884 : ui32, func_arg = 4 : ui32, state_table_idx = 0 : ui8}
    }
  }
}

// -----

// A `configured` load_pdi only marks where control packets configured a device
// for aie-assign-runtime-sequence-bd-ids, which erases it; it loads nothing.
module {
  aie.device(npu2) @two {
    %t = aie.tile(0, 0)
  }
  aie.device(npu2) {
    aie.runtime_sequence @seq_configured_marker(%arg0: memref<8xi32>) {
      // expected-error @+1 {{only marks where control packets configured @two and loads nothing}}
      aiex.npu.load_pdi {device_ref = @two, expand_mode = 3 : i32}
    }
  }
}
