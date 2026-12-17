//===- aie4_config_ucdma_inline_window.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A write of the user's between the aiex.npu.write_reset and the
// aiex.npu.write_config is not part of the reset, so the window in which
// register values are known starts at the configuration: its masked writes of
// Core_Control (the reset pulse of core (0, 2)) are not known and stay
// MASK_WRITE_32, and end the chain before them. The user's write stays a
// register write.

// RUN: rm -rf aie4_config_ucdma_inline_window_prj && mkdir -p aie4_config_ucdma_inline_window_prj
// RUN: aie-opt --aie-npu-to-cert --cert-legalize-pages %s | aie-translate --aie-cert-to-asm -o aie4_config_ucdma_inline_window_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_inline_window_prj/out.asm

// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@chain_{{[0-9]+}}
// CHECK-NEXT: WRITE_32 {{ *}}0x00001000, 0x00000001
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000000
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@chain_{{[0-9]+}}

module {
  aie.device(npu3_1col) @cfg {
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %buf0 = aie.buffer(%t01) {address = 0 : i32} : memref<16xi32>
    %prod = aie.lock(%t01, 0) {init = 1 : i32}
    %cons = aie.lock(%t01, 1)
    aie.memtile_dma(%t01) {
      %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      %c0 = arith.constant 1 : i32
      aie.use_lock(%prod, AcquireGreaterEqual, %c0)
      aie.dma_bd(%buf0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.use_lock(%cons, Release, %c0)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
    aie.core(%t02) {
      aie.end
    }
  }
  aie.device(npu3_1col) @main {
    %t00 = aie.tile(0, 0)
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      %a = arith.constant 4096 : i32
      %v = arith.constant 1 : i32
      aiex.npu.write32(%a, %v) : i32, i32
      aiex.npu.write_config @cfg
    }
  }
}
