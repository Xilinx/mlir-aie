//===- aie4_config_ucdma_writes.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 the plain writes of a generated configuration go through uC-DMA
// chains, as the reset's do: a scattered word is a one-word BD, words that are
// contiguous in one tile are one BD, and equal payloads share a global. The
// maskpoll stays in place between the chains.
//
// The writes, in npu3_1col core tile (0, 2) (base 0x600000): lock 0 and lock 1
// (0x6ae000, 0x6ae010) with the same value, three consecutive BD 0 words
// (0x6ac000..0x6ac008), the last word of the tile's address window and the
// first of the next tile's (0x6ffffc, 0x700000), then a poll of lock 0 and a
// write of lock 2.

// RUN: rm -rf aie4_config_ucdma_writes_prj && mkdir -p aie4_config_ucdma_writes_prj/sec
// RUN: aie-opt --aie-npu-to-cert --cert-legalize-pages %s | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_config_ucdma_writes_prj/sec -o aie4_config_ucdma_writes_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_writes_prj/sec/main.asm

// The reset's last poll, then the chain holding the rest of the reset and the
// writes before the poll, the poll, and the chain of the write after it.
// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C1:chain_[0-9]+]]
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x006ae000, 0x0000003f, 0x00000001
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C2:chain_[0-9]+]]
// CHECK-NOT: WRITE_32

// The two locks share a payload, the BD words are one three-word BD, and the
// two words of different tiles are not joined; the 5 is shared.
// CHECK: [[C1]]:
// CHECK: UC_DMA_BD {{ *}}0, 0x006ae000, @[[ONE:config_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ae010, @[[ONE]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ac000, @config_{{[0-9]+}}, 3, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ffffc, @[[FIVE:config_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00700000, @[[FIVE]], 1, 0, 0
// CHECK: [[C2]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ae020, @[[ONE]], 1, 0, 0
// CHECK: [[ONE]]:
// CHECK-NEXT: .long {{ *}}0x00000001
// CHECK: .long {{ *}}0x00001111
// CHECK-NEXT: .long {{ *}}0x00002222
// CHECK-NEXT: .long {{ *}}0x00003333
// CHECK: [[FIVE]]:
// CHECK-NEXT: .long {{ *}}0x00000005


module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %c0 = arith.constant 0x6ae000 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 0x6ae010 : i32
      %c3 = arith.constant 0x6ac000 : i32
      %c4 = arith.constant 0x1111 : i32
      %c5 = arith.constant 0x6ac004 : i32
      %c6 = arith.constant 0x2222 : i32
      %c7 = arith.constant 0x6ac008 : i32
      %c8 = arith.constant 0x3333 : i32
      %c9 = arith.constant 0x6ffffc : i32
      %c10 = arith.constant 5 : i32
      %c11 = arith.constant 0x700000 : i32
      %c12 = arith.constant 0x3f : i32
      %c13 = arith.constant 0x6ae020 : i32
      aiex.npu.write32(%c0, %c1) : i32, i32
      aiex.npu.write32(%c2, %c1) : i32, i32
      aiex.npu.write32(%c3, %c4) : i32, i32
      aiex.npu.write32(%c5, %c6) : i32, i32
      aiex.npu.write32(%c7, %c8) : i32, i32
      aiex.npu.write32(%c9, %c10) : i32, i32
      aiex.npu.write32(%c11, %c10) : i32, i32
      aiex.npu.maskpoll(%c0, %c1, %c12) : i32, i32, i32
      aiex.npu.write32(%c13, %c1) : i32, i32
    }
    aie.runtime_sequence @seq() {
    }
  }
}
