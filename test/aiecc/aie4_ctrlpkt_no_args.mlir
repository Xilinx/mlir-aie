// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu_aie4
// RUN: aiecc --get-full-elf --load-pdi-to-ctrl-pkt --dump-intermediates --tmpdir=%t/work --output-dir=%t %s
// RUN: FileCheck %s --check-prefix=DMA < %t/work/ctrlpkt_to_dma.mlir
// RUN: FileCheck %s --check-prefix=BD < %t/work/ctrlpkt_npu_lowered.mlir
// RUN: FileCheck %s --check-prefix=PATCH < %t/work/full_elf_main_sequence.aie4_patch_info.json
// RUN: llvm-readelf -S -r %t/aie.elf | FileCheck %s --check-prefix=ELF

// The overlay coverage trial reparses the printed run. With no host buffers
// the control-packet payload occupies slot zero.
// PATCH: "size_in_bytes": 69676
// PATCH: "xrt_id": 0
// ELF: .ctrlpkt-0.0 PROGBITS
// ELF: .ctrlpkt-0 + 0

// One word beyond eight full batches (8 * 128 * 16 words) forces a ninth
// transfer on a channel with eight BDs. Each batch has one routing header
// and one control word per packet. The tail has one word of data.
// DMA-COUNT-8: aie.dma_bd({{.*}} len = 2177)
// DMA: aie.dma_bd({{.*}} offset = 17416 len = 3)
// DMA-NOT: aie.dma_bd(

// Wait before reusing BD 0 for the tail at byte 8 * 2177 * 4, then wait
// for its completion. The patch covers all (17416 + 3) * 4 bytes.
// BD-COUNT-8: aiex.npu.sync(
// BD: aiex.npu.blockwrite({{.*}}) {address = 99072 : ui32}
// BD: %[[OFFSET:.*]] = arith.constant 69664 : i32
// BD: aiex.npu.address_patch(%[[OFFSET]] : i32) {addr = 99076 : ui32, arg_idx = 0 : i32}
// BD: aiex.npu.sync(
// BD-NOT: aiex.npu.address_patch

module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @sequence() {
      aiex.configure @a {
        aiex.run @run() : ()
      }
    }
  }
  aie.device(npu3_1col) @a {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {address = 16384 : i32, sym_name = "buf"} : memref<16385xi32> = dense<7>
    aie.runtime_sequence @run() {}
  }
}
