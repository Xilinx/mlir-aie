//===- aie4_config_ucdma_mask.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A masked write in an AIE4 generated configuration is written as a plain
// block write of the value it produces only when the writes before it fix the
// whole word and the register is Core_Control or an ordinary
// DMA data channel's control register. Any other masked write stays a CERT
// MASK_WRITE_32, which also ends the chain.
//
// In npu3_1col core tile (0, 2) (base 0x600000), in order:
// - DMA_S2MM_0_Ctrl (0x6ace00) is written 0xf0, then masked with 0x2: known,
//   a plain write of 0xf2;
// - lock 2 (0x6ae020) is masked without a write before it: unknown, stays;
// - Core_Processor_Bus (0x6a3060) is written, then masked: not a control
//   register, stays;
// - 0x6ffffc is written, then masked: not in the register database, stays;
// - lock 3 (0x6ae030) is written 0x10, then masked with 1: a running DMA or
//   core can change a lock value, so it stays, even before the first queue
//   push (0x6ace04);
// - lock 4 (0x6ae040) is written 0x10, then masked: stays;
// - DMA_S2MM_0_Ctrl is masked again: still known, folds to 0xf6.
// On the shim, DMA_CONTROL_MM2S_0_CTRL stays masked even after a known write.

// RUN: rm -rf aie4_config_ucdma_mask_prj && mkdir -p aie4_config_ucdma_mask_prj/sec
// RUN: aie-opt --aie-npu-to-cert --cert-legalize-pages %s | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_config_ucdma_mask_prj/sec -o aie4_config_ucdma_mask_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_mask_prj/sec/main.asm

// The mask writes stay in place, each between chains of the writes around it.
// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C1:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006ae020, 0x00000003, 0x00000001
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C2:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006a3060, 0x00000001, 0x00000000
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C3:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006ffffc, 0x00000008, 0x00000008
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C4:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006ae030, 0x00000001, 0x00000001
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C5:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006ae040, 0x00000001, 0x00000001
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C6:chain_[0-9]+]]
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x00018560, 0x00000001, 0x00000001
// CHECK-NOT: MASK_WRITE_32

// CHECK: [[C1]]:
// CHECK: UC_DMA_BD {{ *}}0, 0x006ace00, @[[F0:config_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ace00, @[[F2:config_[0-9]+]], 1, 0, 0
// CHECK: [[C2]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3060, @[[ONE:config_[0-9]+]], 1, 0, 0
// CHECK: [[C3]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ffffc, @[[SEVEN:config_[0-9]+]], 1, 0, 0
// CHECK: [[C4]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ae030, @[[X10:config_[0-9]+]], 1, 0, 0
// CHECK: [[C5]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ace04, @{{config_[0-9]+}}, 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ae040, @[[X10]], 1, 0, 0
// CHECK: [[C6]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ace00, @[[F6:config_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00018560, @{{[^,]+}}, 1, 0, 0
// CHECK: [[F0]]:
// CHECK-NEXT: .long {{ *}}0x000000f0
// CHECK: [[F2]]:
// CHECK-NEXT: .long {{ *}}0x000000f2
// CHECK: [[X10]]:
// CHECK-NEXT: .long {{ *}}0x00000010
// CHECK: [[F6]]:
// CHECK-NEXT: .long {{ *}}0x000000f6

module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %c0 = arith.constant 0x6ace00 : i32
      %c1 = arith.constant 0xf0 : i32
      %c2 = arith.constant 2 : i32
      %c3 = arith.constant 0x6ae020 : i32
      %c4 = arith.constant 1 : i32
      %c5 = arith.constant 3 : i32
      %c6 = arith.constant 0x6a3060 : i32
      %c7 = arith.constant 0 : i32
      %c8 = arith.constant 0x6ffffc : i32
      %c9 = arith.constant 7 : i32
      %c10 = arith.constant 8 : i32
      %c11 = arith.constant 0x6ae030 : i32
      %c12 = arith.constant 0x10 : i32
      %c13 = arith.constant 0x6ace04 : i32
      %c14 = arith.constant 0x6ae040 : i32
      %c15 = arith.constant 4 : i32
      %ctrl = arith.constant 0x18560 : i32
      aiex.npu.write32(%c0, %c1) : i32, i32
      aiex.npu.maskwrite32(%c0, %c2, %c2) : i32, i32, i32
      aiex.npu.maskwrite32(%c3, %c4, %c5) : i32, i32, i32
      aiex.npu.write32(%c6, %c4) : i32, i32
      aiex.npu.maskwrite32(%c6, %c7, %c4) : i32, i32, i32
      aiex.npu.write32(%c8, %c9) : i32, i32
      aiex.npu.maskwrite32(%c8, %c10, %c10) : i32, i32, i32
      aiex.npu.write32(%c11, %c12) : i32, i32
      aiex.npu.maskwrite32(%c11, %c4, %c4) : i32, i32, i32
      aiex.npu.write32(%c13, %c4) : i32, i32
      aiex.npu.write32(%c14, %c12) : i32, i32
      aiex.npu.maskwrite32(%c14, %c4, %c4) : i32, i32, i32
      aiex.npu.maskwrite32(%c0, %c15, %c15) : i32, i32, i32
      aiex.npu.write32(%ctrl, %c7) : i32, i32
      aiex.npu.maskwrite32(%ctrl, %c4, %c4) : i32, i32, i32
    }
    aie.runtime_sequence @seq() {
    }
  }
}
