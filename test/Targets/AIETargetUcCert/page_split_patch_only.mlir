// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu
// RUN: aie-opt -cert-legalize-pages %s -o %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: aie-translate -aie-cert-to-asm %t.mlir -o %t.asm
// RUN: %aiebu_asm -t aie2ps -c %t.asm -o %t.elf

// The first two pushes and the nops fill 8192 estimated bytes, with the code
// at a 16-byte boundary. The patch on the next page needs its own copy of @b
// even though that page never pushes @b. Counting only the patch instruction
// would leave @cc on an oversized page.
// CHECK: aiex.cert.page
// CHECK: aiex.cert.uc_dma_write_des_sync(@ca)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@cb)
// CHECK-NEXT: aiex.cert.nop
// CHECK-NEXT: aiex.cert.nop
// CHECK-NEXT: }
// CHECK: aiex.cert.page
// CHECK: aiex.cert.apply_offset_57(@b, 1, 0)
// CHECK: aiex.cert.page
// CHECK: aiex.cert.uc_dma_write_des_sync(@cc)
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @a : memref<1200xi32> = dense<0>
  memref.global "private" constant @b : memref<828xi32> = dense<0>
  memref.global "private" constant @c : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @ca { aiex.cert.uc_dma_bd @a, 0, 1200, false }
  aiex.cert.uc_dma_chain @cb { aiex.cert.uc_dma_bd @b, 0, 828, false }
  aiex.cert.uc_dma_chain @cc { aiex.cert.uc_dma_bd @c, 0, 1300, false }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@ca)
      aiex.cert.uc_dma_write_des_sync(@cb)
      aiex.cert.nop
      aiex.cert.nop
      aiex.cert.apply_offset_57(@b, 1, 0)
      aiex.cert.uc_dma_write_des_sync(@cc)
    }
  }
}
