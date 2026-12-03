//===- resident_buffer_reload.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Two devices hold a buffer resident on the same global. On npu1, reloading
// from one to the other without a teardown clears the array underneath it; an
// npu2 reset keeps data memory.

// RUN: aie-opt --aie-expand-load-pdi --verify-diagnostics %s
// RUN: sed -e 's/aie.device(npu1)/aie.device(npu2)/' -e '/expected-/d' %s | aie-opt --aie-expand-load-pdi | FileCheck %s --check-prefix=NPU2

// NPU2: aiex.npu.write_config @dev1
// NPU2: aiex.npu.write_config @dev2

module {
  memref.global "private" @w : memref<16xi32>

  aie.device(npu1) @dev1 {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "buf1", resident = @w} : memref<16xi32>
  }

  aie.device(npu1) @dev2 {
    %tile = aie.tile(0, 2)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%tile) {sym_name = "buf2", resident = @w} : memref<16xi32>
  }

  aie.device(npu1) @main {
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aiex.npu.load_pdi { device_ref = @dev1 }
      // expected-error@+1 {{'aiex.npu.load_pdi' op resets the array between @dev1 and @dev2, which both hold a buffer resident on @w; needs --reconfig-teardown}}
      aiex.npu.load_pdi { device_ref = @dev2 }
    }
  }
}
