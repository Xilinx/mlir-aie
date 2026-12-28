// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// cert.apply_offset_57 adds a buffer address to the BD template in memory,
// where an address_patch writes buffer address + arg_plus into the register.
// So each patched template is private to its BD and holds arg_plus.

// RUN: aie-opt --aie-dma-tasks-to-npu --aie-dma-to-npu --aie-npu-to-cert --split-input-file %s | FileCheck %s
// RUN: aie-opt --aie-dma-tasks-to-npu --aie-dma-to-npu --aie-npu-to-cert --split-input-file %s | aie-translate --aie-cert-to-asm --split-input-file | FileCheck %s --check-prefix=ASM

// A DMA task writes its offset into the template as well as into
// arg_plus. Setting the word, rather than adding to it, keeps it 32.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: memref.global "private" constant @[[T:[a-z_0-9]+]] : memref<8xi32> = dense<[16, 32, 0, 0,
// CHECK: aiex.cert.apply_offset_57(@[[T]], 1, 0)
// ASM: APPLY_OFFSET_57        @[[ASMT:[a-z_0-9]+]], 1, 0
// ASM: [[ASMT]]:
// ASM-NEXT: .long           0x00000010
// ASM-NEXT: .long           0x00000020
module {
  aie.device(xcve3858) {
    %shim = aie.tile(0, 0)
    aie.runtime_sequence @seq(%a: memref<64xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%a : memref<64xi32> offset = 8 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// An i32 arg_plus is unsigned: offsets from 2 GiB up are valid.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: memref.global "private" constant @t : memref<2xi32> = dense<[1, -2147483648]>
// CHECK: aiex.cert.apply_offset_57(@t, 1, 0)
// ASM: APPLY_OFFSET_57        @t, 1, 0
// ASM: t:
// ASM-NEXT: .long           0x00000001
// ASM-NEXT: .long           0x80000000
module {
  aie.device(xcve3858) {
    memref.global "private" constant @t : memref<2xi32> = dense<[1, 0]>
    aie.runtime_sequence @seq(%a: memref<64xi32>) {
      %0 = memref.get_global @t : memref<2xi32>
      aiex.npu.blockwrite(%0) {address = 36864 : ui32} : memref<2xi32>
      %c2g = arith.constant -2147483648 : i32
      aiex.npu.address_patch(%c2g : i32) {addr = 36868 : ui32, arg_idx = 0 : i32}
    }
  }
}
