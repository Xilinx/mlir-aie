//===- aie4_configure_reset_ucdma.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 partition reset writes plain values, not masked ones, and sends
// them through uC-DMA chains instead of one CERT register write each: a core's
// Enable_Events is written 0 and then its Core_Control whole (Reset=1,
// Enable=0, then Reset=0), and a DMA channel's control register is written
// with only Reset set before Q2 writes its default. Only the Core_Control readbacks stay register polls, so they
// split the chains.

// RUN: rm -rf aie4_configure_reset_ucdma_prj && split-file %s aie4_configure_reset_ucdma_prj
// RUN: aie-opt --aie-expand-load-pdi="inline-config=true" aie4_configure_reset_ucdma_prj/seq.mlir | FileCheck %s --check-prefix=MLIR --implicit-check-not=aiex.npu.maskwrite32 --implicit-check-not=aiex.npu.write32
// RUN: mkdir -p aie4_configure_reset_ucdma_prj/v1_c1
// RUN: aie-opt --convert-aie-to-transaction --aie-npu-to-cert --cert-legalize-pages="fill-pages=true" aie4_configure_reset_ucdma_prj/c1.mlir | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_configure_reset_ucdma_prj/v1_c1 -o aie4_configure_reset_ucdma_prj/v1_c1.asm
// RUN: sed -e '/^\.include main\.asm$/r aie4_configure_reset_ucdma_prj/v1_c1/main.asm' -e '/^\.include main\.asm$/d' aie4_configure_reset_ucdma_prj/v1_c1.asm > aie4_configure_reset_ucdma_prj/v1_c1.inl.asm
// RUN: mkdir -p aie4_configure_reset_ucdma_prj/v1_c3
// RUN: aie-opt --convert-aie-to-transaction --aie-npu-to-cert --cert-legalize-pages="fill-pages=true" aie4_configure_reset_ucdma_prj/c3.mlir | aie-translate --aie-cert-to-asm --cert-section-dir=aie4_configure_reset_ucdma_prj/v1_c3 -o aie4_configure_reset_ucdma_prj/v1_c3.asm
// RUN: sed -e '/^\.include main\.asm$/r aie4_configure_reset_ucdma_prj/v1_c3/main.asm' -e '/^\.include main\.asm$/d' aie4_configure_reset_ucdma_prj/v1_c3.asm > aie4_configure_reset_ucdma_prj/v1_c3.inl.asm
// RUN: cat aie4_configure_reset_ucdma_prj/v1_c1.inl.asm aie4_configure_reset_ucdma_prj/v1_c3.inl.asm | FileCheck %s

// The reset as transaction ops (npu3_1col): the block writes of the value
// that Core_Control holds (2) and of 0 are one word each. Core (0,2..5)
// Core_Control is at 0x6a3000 (6959104), 0x7a3000, 0x8a3000 and 0x9a3000.
// MLIR-LABEL: aie.device(npu3_1col)
// MLIR-DAG: memref.global "private" constant @[[HELDSYM:reset_[0-9]+]] : memref<1xi32> = dense<2>
// MLIR-DAG: memref.global "private" constant @[[ZEROSYM:reset_[0-9]+]] : memref<1xi32> = dense<0>
// MLIR-LABEL: aie.runtime_sequence @seq
// MLIR-DAG: %[[HELD:.+]] = memref.get_global @[[HELDSYM]] : memref<1xi32>
// MLIR-DAG: %[[ZERO:.+]] = memref.get_global @[[ZEROSYM]] : memref<1xi32>
// Q0: every core's Enable_Events cleared (0x6a3008 = 6959112, ...), then the
// core held in reset with its enable clear.
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 6959112 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[HELD]]) {address = 6959104 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 8007688 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[HELD]]) {address = 8007680 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 9056264 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[HELD]]) {address = 9056256 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 10104840 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[HELD]]) {address = 10104832 : ui32} : memref<1xi32>
// QB: the readbacks stay polls, in place.
// MLIR-NEXT: aiex.npu.maskpoll(%c6959104_i32, %c2_i32, %c3_i32) : i32, i32, i32
// MLIR-NEXT: aiex.npu.maskpoll(%c8007680_i32, %c2_i32, %c3_i32) : i32, i32, i32
// MLIR-NEXT: aiex.npu.maskpoll(%c9056256_i32, %c2_i32, %c3_i32) : i32, i32, i32
// MLIR-NEXT: aiex.npu.maskpoll(%c10104832_i32, %c2_i32, %c3_i32) : i32, i32, i32
// Q1: the channel control registers (memtile DMA_S2MM_0_Ctrl at 0x109e00, core
// (0,5) DMA_MM2S_0_Ctrl at 0x9ace10) written with Reset set and nothing else.
// Reset is bit 1 here as in Core_Control, so the value is also 2 and shares
// Q0's payload.
// MLIR: aiex.npu.blockwrite(%[[HELD]]) {address = 1089024 : ui32} : memref<1xi32>
// MLIR: aiex.npu.blockwrite(%[[HELD]]) {address = 10145296 : ui32} : memref<1xi32>
// Q2: the same registers, written with their defaults.
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 1089024 : ui32} : memref<1xi32>
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 10145296 : ui32} : memref<1xi32>
// Q2p: the first memtile pad value (0x109f70).
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 1089392 : ui32} : memref<1xi32>
// Q2s: the shim data channel defaults, from DMA_S2MM_0_Ctrl (0x18540) to
// DMA_MM2S_3_Ctrl (0x58558).
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 99648 : ui32} : memref<1xi32>
// MLIR: aiex.npu.blockwrite(%[[ZERO]]) {address = 361816 : ui32} : memref<1xi32>
// Q3: every core released, with its enable still clear.
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 6959104 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 8007680 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 9056256 : ui32} : memref<1xi32>
// MLIR-NEXT: aiex.npu.blockwrite(%[[ZERO]]) {address = 10104832 : ui32} : memref<1xi32>

// In CERT (npu3_1col, one page): Q0 is one chain with two descriptors per core,
// the polls follow, and everything else up to the end of the job, the design's
// own configuration included, is a second chain. Both chains' last descriptor
// ends the chain; the others continue it.
// CHECK-LABEL: .partition 1column
// CHECK: START_JOB {{[0-9]+}}
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[C0:chain_[0-9]+]]
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x007a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x008a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[CM:chain_[0-9]+]]
// CHECK-NOT: {{POLL_32|WRITE_32|uC_DMA_WRITE_DES_SYNC}}
// CHECK: END_JOB
// CHECK: EOF
// Q0's chain: for each core, 0 to its Enable_Events, then the held value, 2,
// to its Core_Control.
// CHECK: [[C0]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3008, @[[ZERO:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[HELD:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3008, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3000, @[[HELD]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x008a3008, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x008a3000, @[[HELD]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x009a3008, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x009a3000, @[[HELD]], 1, 0, 0
// The rest: S, then the DMA channels with Reset set (2, the same payload as
// Q0's) and with defaults (0), the pad values, the shim channels, the cores
// released (0), and the design's own configuration, memtile lock 0 (1).
// CHECK: [[CM]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00008000, @reset_{{[0-9]+}}, 2, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x00109e00, @[[HELD]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00109e08, @[[HELD]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x009ace10, @[[HELD]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00109e00, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00109e08, @[[ZERO]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x009ace10, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00109f70, @[[ZERO]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x00018540, @[[ZERO]], 1, 0, 1
// CHECK: UC_DMA_BD {{ *}}0, 0x00058558, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3000, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x008a3000, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x009a3000, @[[ZERO]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00110000, @[[LOCK:config_[0-9]+]], 1, 0, 0
// CHECK-NOT: UC_DMA_BD
// The payloads those descriptors share.
// CHECK-DAG: [[HELD]]:{{[[:space:]]+}}.long {{ *}}0x00000002
// CHECK-DAG: [[ZERO]]:{{[[:space:]]+}}.long {{ *}}0x00000000
// CHECK-DAG: [[LOCK]]:{{[[:space:]]+}}.long {{ *}}0x00000001

// The whole npu3 partition, three columns: more descriptors than fit one cert
// page. Q0 is still one chain, ahead of all twelve polls (column 0 first,
// column 2 last), and the remaining writes are chains only: no poll or masked
// write. Page legalization cuts the reset between descriptors into several
// pages, and the chain merge never builds a chain larger than its page.
// CHECK-LABEL: .partition 3column
// CHECK: START_JOB {{[0-9]+}}
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[Q0:chain_[0-9]+]]
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x007a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x008a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x009a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x026a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x027a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x028a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x029a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x046a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x047a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x048a3000, 0x00000003, 0x00000002
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x049a3000, 0x00000003, 0x00000002
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC {{ *}}@[[M1:chain_[0-9]+]]
// CHECK: END_JOB
// CHECK: .eop
// The reset continues on later pages, however many the split makes, as chains
// only; the design's lock write is a chain too, the last of them.
// CHECK-NOT: {{POLL_32|WRITE_32}}
// CHECK: uC_DMA_WRITE_DES_SYNC {{ *}}@[[LAST:chain_[0-9]+]]
// CHECK-NOT: {{POLL_32|WRITE_32}}
// CHECK: END_JOB
// CHECK: .eop
// CHECK-NOT: .eop
// CHECK: EOF
// CHECK: [[Q0]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3008, @[[ZERO3:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x006a3000, @[[HELD3:reset_[0-9]+]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x007a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x008a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x008a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x009a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x009a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x026a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x026a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x027a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x027a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x028a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x028a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x029a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x029a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x046a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x046a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x047a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x047a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x048a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x048a3000, @[[HELD3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x049a3008, @[[ZERO3]], 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x049a3000, @[[HELD3]], 1, 0, 0
// The first chain after the polls starts with S. The last chain ends with the
// cores' release and the lock write.
// CHECK: [[M1]]:
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00008000, @reset_{{[0-9]+}}, 2, 0, 1
// CHECK: [[LAST]]:
// CHECK: UC_DMA_BD {{ *}}0, 0x049a3000, @reset_{{[0-9]+}}, 1, 0, 1
// CHECK-NEXT: UC_DMA_BD {{ *}}0, 0x00110000, @config_{{[0-9]+}}, 1, 0, 0
// CHECK-NOT: UC_DMA_BD

//--- seq.mlir
module {
  aie.device(npu3_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
    }
  }
}

//--- c1.mlir
module {
  aie.device(npu3_1col) @main {
    %t = aie.tile(0, 1)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
}

//--- c3.mlir
module {
  aie.device(npu3) @main {
    %t = aie.tile(0, 1)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
}
