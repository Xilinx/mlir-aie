//===- aie4_config_ucdma_start.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// In an AIE4 generated configuration, the first queue push and the first core
// enable each start a new chain: aie-npu-to-cert marks their enqueues
// `new_chain`, and cert-legalize-pages merges nothing into the enqueue before
// one, so the writes of the chains before it have landed when it starts. Later
// queue pushes and core enables are plain words.
//
// In npu3_1col, in order: lock 0 and BD 0 word 0 of core tile (0, 2), the
// DMA_S2MM_0_Start_Queue push (0x6ace04, first queue push), the
// DMA_S2MM_1_Ctrl and DMA_S2MM_1_Start_Queue words after it (0x6ace08,
// 0x6ace0c: one BD, the second push is not a starter), the Core_Control of
// core (0, 2) with Enable set (0x6a3000, first core enable), lock 1, and the
// Core_Control of core (0, 3) (0x7a3000, a second enable).

// RUN: aie-opt --aie-npu-to-cert %s | FileCheck %s --check-prefix=IR
// RUN: rm -rf aie4_config_ucdma_start_prj && mkdir -p aie4_config_ucdma_start_prj/sec
// RUN: aie-opt --aie-npu-to-cert --cert-legalize-pages %s | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_config_ucdma_start_prj/sec -o aie4_config_ucdma_start_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_start_prj/sec/main.asm

// Exactly the two starters' enqueues are `new_chain`.
// IR-COUNT-2: aiex.cert.uc_dma_write_des_sync(@{{chain_[0-9]+}}) {new_chain}
// IR-NOT: {new_chain}

// After the merge, three enqueues follow the reset's: the writes up to the
// queue push, the push with what follows it up to the core enable, and the
// enable with the later writes. The last two start where their first word is.
// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C1:chain_[0-9]+]]
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C2:chain_[0-9]+]]
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C3:chain_[0-9]+]]
// CHECK-NEXT: END_JOB

// CHECK: [[C1]]:
// CHECK: UC_DMA_BD {{ *}}0, 0x006ae000, @[[ONE:config_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ac000, @config_{{[0-9]+}}, 1, 0, 0
// CHECK: [[C2]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ace04, @[[ONE]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ace08, @config_{{[0-9]+}}, 2, 0, 0
// CHECK: [[C3]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[ONE]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006ae010, @[[ONE]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3000, @[[ONE]], 1, 0, 0


module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %c0 = arith.constant 0x6ae000 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 0x6ac000 : i32
      %c3 = arith.constant 0x1111 : i32
      %c4 = arith.constant 0x6ace04 : i32
      %c5 = arith.constant 0x6ace08 : i32
      %c6 = arith.constant 2 : i32
      %c7 = arith.constant 0x6ace0c : i32
      %c8 = arith.constant 0x6a3000 : i32
      %c9 = arith.constant 0x6ae010 : i32
      %c10 = arith.constant 0x7a3000 : i32
      aiex.npu.write32(%c0, %c1) : i32, i32
      aiex.npu.write32(%c2, %c3) : i32, i32
      aiex.npu.write32(%c4, %c1) : i32, i32
      aiex.npu.write32(%c5, %c6) : i32, i32
      aiex.npu.write32(%c7, %c1) : i32, i32
      aiex.npu.write32(%c8, %c1) : i32, i32
      aiex.npu.write32(%c9, %c1) : i32, i32
      aiex.npu.write32(%c10, %c1) : i32, i32
    }
    aie.runtime_sequence @seq() {
    }
  }
}
