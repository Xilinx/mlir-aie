//===- aie4_config_ucdma_inline.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Configuration written in line (aiex.npu.write_config after the
// aiex.npu.write_reset the AIE4 verifier requires, as --expand-load-pdis
// places them) goes through uC-DMA chains too. The reset is the start of the
// window in which register values are known, so the configuration's masked
// writes of Core_Control (the reset pulse of core (0, 2)) are plain writes of
// the values they produce: Q3 leaves the register at 0, so setting Reset is
// writing 2 and clearing it writing 0. The first queue push of the
// configuration, the memtile's DMA_S2MM_0_Start_Queue (0x109e04), starts a new
// chain.

// RUN: aie-opt --aie-npu-to-cert %s | FileCheck %s --check-prefix=IR
// RUN: aie-opt --aie-npu-to-cert="config-uc-dma=false" %s | FileCheck %s --check-prefix=OFF --implicit-check-not=new_chain
// RUN: rm -rf aie4_config_ucdma_inline_prj && mkdir -p aie4_config_ucdma_inline_prj
// RUN: aie-opt --aie-npu-to-cert --cert-legalize-pages %s | aie-translate --aie-cert-to-asm -o aie4_config_ucdma_inline_prj/out.asm
// RUN: FileCheck %s --input-file=aie4_config_ucdma_inline_prj/out.asm

// Each configuration starts its own queue chain. With DMA conversion off,
// both keep their masked reset pulses and individual lock writes.
// OFF: aiex.cert.maskwrite32(6959104, 2, 2)
// OFF-NEXT: aiex.cert.maskwrite32(6959104, 2, 0)
// OFF: aiex.cert.write32(1114112, 1)
// OFF: aiex.cert.maskwrite32(6959104, 2, 2)
// OFF-NEXT: aiex.cert.maskwrite32(6959104, 2, 0)
// OFF: aiex.cert.write32(1114112, 1)
// IR-COUNT-2: aiex.cert.uc_dma_write_des_sync(@{{chain_[0-9]+}}) {new_chain}
// IR-NOT: {new_chain}

// Only the first configuration immediately follows a reset. The second
// keeps its masked writes even though it references the same device.
// CHECK: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// CHECK-NEXT: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000000
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC
// CHECK-NEXT: END_JOB

// Q3 releases the last core, then the configuration sets and clears Reset of
// core (0, 2).
// CHECK: UC_DMA_BD {{ *}}0, 0x009a3000, @[[ZERO:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[HELD:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[ZERO]], 1, 0, 1
// Both configurations convert the lock initializer and the queue push.
// CHECK: UC_DMA_BD {{ *}}0, 0x00110000, @[[LOCK:config_[0-9]+]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x00109e04, @[[ZERO]], 1, 0, 0
// CHECK: UC_DMA_BD {{ *}}0, 0x00110000, @[[LOCK]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x00109e04, @[[ZERO]], 1, 0, 0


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
      aiex.npu.write_config @cfg
      aiex.npu.write_config @cfg
    }
  }
}
