//===- resident_buffer_survive.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A buffer resident on a global needs the data the last configuration holding
// that global left, so on npu1 no reset may come between them, whatever holds
// the array in between. An npu2 reset keeps data memory, so the same
// sequences expand there.

// RUN: aie-opt --aie-expand-load-pdi --verify-diagnostics --split-input-file %s
// RUN: sed -e 's/aie.device(npu1)/aie.device(npu2)/' -e '/expected-/d' %s | aie-opt --aie-expand-load-pdi --split-input-file | FileCheck %s --check-prefix=NPU2

// A configuration holding nothing resident still resets the array.
// NPU2: aiex.npu.write_config @a
// NPU2: aiex.npu.write_config @b
// NPU2: aiex.npu.write_config @c
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1) @a {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufa", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @b {
    %tile = aie.tile(0, 2)
  }
  aie.device(npu1) @c {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufc", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @main {
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aiex.npu.load_pdi { device_ref = @a }
      // expected-error@+1 {{resets the array between @a and @c, which both hold a buffer resident on @w; needs --reconfig-teardown}}
      aiex.npu.load_pdi { device_ref = @b }
      aiex.npu.load_pdi { device_ref = @c }
    }
  }
}

// -----

// A load this pass leaves alone resets the array too.
// NPU2: aiex.npu.write_config @a
// NPU2: aiex.npu.load_pdi {device_ref = @b, expand_mode = 0 : i32}
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1) @a {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufa", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @b {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufb", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @main {
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aiex.npu.load_pdi { device_ref = @a }
      // expected-error@+1 {{resets the array between @a and @b, which both hold a buffer resident on @w; needs --reconfig-teardown}}
      aiex.npu.load_pdi { device_ref = @b, expand_mode = 0 : i32 }
    }
  }
}

// -----

// The array starts configured as the sequence's own device.
// NPU2: aiex.npu.write_config @b
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1) @own {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufown", resident = @w} : memref<16xi32>
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      // expected-error@+1 {{resets the array between @own and @b, which both hold a buffer resident on @w; needs --reconfig-teardown}}
      aiex.npu.load_pdi { device_ref = @b }
    }
  }
  aie.device(npu1) @b {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufb", resident = @w} : memref<16xi32>
  }
}

// -----

// The firmware skips a load of the PDI it loaded last, also across dispatches,
// so the array keeps the resident data.
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1) @a {
    %tile = aie.tile(0, 2)
    %buf = aie.buffer(%tile) {sym_name = "bufa", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @main {
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aiex.npu.load_pdi { device_ref = @a, expand_mode = 0 : i32 }
      aiex.npu.load_pdi { device_ref = @a, expand_mode = 0 : i32 }
    }
  }
}

// -----

// The host runs the sequence again, so its last configuration precedes its
// first.
// NPU2: aiex.npu.write_config @c
// NPU2: aiex.npu.write_config @b
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1) @c {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "bufc", resident = @w} : memref<16xi32>
  }
  aie.device(npu1) @b {
    %tile = aie.tile(0, 2)
  }
  aie.device(npu1) @main {
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aiex.npu.load_pdi { device_ref = @c }
      // expected-error@+1 {{resets the array between @c and @c, which both hold a buffer resident on @w when the sequence runs again; needs --reconfig-teardown}}
      aiex.npu.load_pdi { device_ref = @b }
    }
  }
}
