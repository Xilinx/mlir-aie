//===- aie4_config_ucdma_off.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// With config-uc-dma=false, the configuration of an AIE4 generated configure
// sequence is written with one CERT register write per write, masked writes
// included, and no enqueue is `new_chain`. The partition reset still goes
// through chains. The default is checked by the other aie4_config_ucdma tests.

// RUN: aie-opt --aie-npu-to-cert="config-uc-dma=false" %s | FileCheck %s --check-prefix=IR
// RUN: rm -rf aie4_config_ucdma_off_prj && mkdir -p aie4_config_ucdma_off_prj/sec
// RUN: aie-opt --aie-npu-to-cert="config-uc-dma=false" --cert-legalize-pages %s | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_config_ucdma_off_prj/sec -o aie4_config_ucdma_off_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_off_prj/sec/main.asm

// IR-NOT: {new_chain}

// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@chain_{{[0-9]+}}
// CHECK-NEXT: WRITE_32 {{ *}}0x006ae000, 0x00000001
// CHECK-NEXT: WRITE_32 {{ *}}0x006ac000, 0x00001111
// CHECK-NEXT: WRITE_32 {{ *}}0x006ac004, 0x00002222
// CHECK-NEXT: WRITE_32 {{ *}}0x006ace00, 0x000000f0
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006ace00, 0x00000002, 0x00000002
// CHECK-NEXT: WRITE_32 {{ *}}0x006ace04, 0x00000001
// CHECK-NEXT: WRITE_32 {{ *}}0x006a3000, 0x00000001
// CHECK-NEXT: END_JOB
// CHECK-NOT: @config_


module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %c0 = arith.constant 0x6ae000 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 0x6ac000 : i32
      %c3 = arith.constant 0x1111 : i32
      %c4 = arith.constant 0x6ac004 : i32
      %c5 = arith.constant 0x2222 : i32
      %c6 = arith.constant 0x6ace00 : i32
      %c7 = arith.constant 0xf0 : i32
      %c8 = arith.constant 2 : i32
      %c9 = arith.constant 0x6ace04 : i32
      %c10 = arith.constant 0x6a3000 : i32
      aiex.npu.write32(%c0, %c1) : i32, i32
      aiex.npu.write32(%c2, %c3) : i32, i32
      aiex.npu.write32(%c4, %c5) : i32, i32
      aiex.npu.write32(%c6, %c7) : i32, i32
      aiex.npu.maskwrite32(%c6, %c8, %c8) : i32, i32, i32
      aiex.npu.write32(%c9, %c1) : i32, i32
      aiex.npu.write32(%c10, %c1) : i32, i32
    }
    aie.runtime_sequence @seq() {
    }
  }
}
