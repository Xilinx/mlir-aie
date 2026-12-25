//===- inline_symbols.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --convert-aie-to-transaction --aie-substitute-shim-dma-allocations --aie-dma-tasks-to-npu --aie-dma-to-npu --aie-npu-to-cert %s | FileCheck %s

// Test that symbol definitions (like shim_dma_allocation) are properly preserved
// when inlining runtime sequences from other devices, and can be lowered through
// DMA task lowering to CERT.

module {
  aie.device(npu2) @main {
    %tile00 = aie.tile(0, 0)

    aie.runtime_sequence @main_seq(%arg0: memref<64xi32>) {
      aiex.configure @config_with_symbols {
        aiex.run @seq_with_dma(%arg0) : (memref<64xi32>)
      }
    }
  }

  // The referenced device is absorbed into the main device as a cert.section
  // and the original @config_with_symbols device is removed from output
  aie.device(npu2) @config_with_symbols {
    %tile20 = aie.tile(2, 0)
    aie.shim_dma_allocation @buffer_in(%tile20, S2MM, 0)

    aie.runtime_sequence @seq_with_dma(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @buffer_in {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// CHECK: aie.device(npu2) {
// CHECK-NOT: aie.device(npu2) @config_with_symbols

// CHECK: aie.tile(2, 0)
// CHECK: aie.shim_dma_allocation @buffer_in

// Main control flow: a bare cert.job (a page is only formed later by
// cert-legalize-pages).
// CHECK: aiex.cert.job({{[0-9]+}}) {

// The configure op is converted to cert.load_pdi
// CHECK-NEXT: aiex.cert.load_pdi(1, @config_with_symbols)

// The inlined dma_configure_task_for operation is lowered to CERT DMA ops
// CHECK-NEXT: aiex.cert.apply_offset_57(@blockwrite_data_0, 1, 0)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@chain_0)
// CHECK-NEXT: aiex.cert.write32(67228164, 0)

// CHECK-NEXT: }

// The referenced device's configure sequence becomes a cert.section
// CHECK: aiex.cert.section @config_with_symbols {
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job({{[0-9]+}}) {
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: }
