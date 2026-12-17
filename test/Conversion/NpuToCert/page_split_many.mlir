//===- page_split_many.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages %s | FileCheck %s

// Two 1300-word pushes never share a page. The patch of @t stays with the
// write and the push after it, so the third page starts at the patch. Each
// new page continues the job ids in order.
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job(5) {
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job(6) {
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c2)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job(7) {
// CHECK-NEXT: aiex.cert.apply_offset_57(@t, 1, 0)
// CHECK-NEXT: aiex.cert.write32(4096, 1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@ct)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job(8) {
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c3)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job(9) {
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c4)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  memref.global "private" constant @t : memref<1300xi32> = dense<0>
  memref.global "private" constant @d3 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d4 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 { aiex.cert.uc_dma_bd @d1, 0, 1300, false }
  aiex.cert.uc_dma_chain @c2 { aiex.cert.uc_dma_bd @d2, 0, 1300, false }
  aiex.cert.uc_dma_chain @ct { aiex.cert.uc_dma_bd @t, 0, 1300, false }
  aiex.cert.uc_dma_chain @c3 { aiex.cert.uc_dma_bd @d3, 0, 1300, false }
  aiex.cert.uc_dma_chain @c4 { aiex.cert.uc_dma_bd @d4, 0, 1300, false }
  aiex.cert.job(5) {
    aiex.cert.uc_dma_write_des_sync(@c1)
    aiex.cert.uc_dma_write_des_sync(@c2)
    aiex.cert.apply_offset_57(@t, 1, 0)
    aiex.cert.write32(0x1000, 1)
    aiex.cert.uc_dma_write_des_sync(@ct)
    aiex.cert.uc_dma_write_des_sync(@c3)
    aiex.cert.uc_dma_write_des_sync(@c4)
  }
}
