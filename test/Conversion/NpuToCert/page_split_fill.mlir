//===- page_split_fill.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An oversized single-job page is cut where the earlier page is as full as
// fits, whether or not fill-pages is given, and a page that fits is not split.
// A page of several jobs is never cut (see page_split_diagnostics.mlir).

// RUN: aie-opt -cert-legalize-pages --split-input-file %s | FileCheck %s
// RUN: aie-opt -cert-legalize-pages="fill-pages=true" --split-input-file %s | FileCheck %s

// One job of six pushes of about 2.4 KB each is cut inside the job, continuing
// as the next job id on the next page: two pages of three. Consecutive pushes
// on a page merge into one chain named after the last.

// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@x3)
// CHECK-NEXT: }
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(2)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@x6)
// CHECK-NEXT: }
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @e1 : memref<600xi32> = dense<1>
  memref.global "private" constant @e2 : memref<600xi32> = dense<2>
  memref.global "private" constant @e3 : memref<600xi32> = dense<3>
  memref.global "private" constant @e4 : memref<600xi32> = dense<4>
  memref.global "private" constant @e5 : memref<600xi32> = dense<5>
  memref.global "private" constant @e6 : memref<600xi32> = dense<6>
  aiex.cert.uc_dma_chain @x1 {
    aiex.cert.uc_dma_bd @e1, 0, 600, false
  }
  aiex.cert.uc_dma_chain @x2 {
    aiex.cert.uc_dma_bd @e2, 0, 600, false
  }
  aiex.cert.uc_dma_chain @x3 {
    aiex.cert.uc_dma_bd @e3, 0, 600, false
  }
  aiex.cert.uc_dma_chain @x4 {
    aiex.cert.uc_dma_bd @e4, 0, 600, false
  }
  aiex.cert.uc_dma_chain @x5 {
    aiex.cert.uc_dma_bd @e5, 0, 600, false
  }
  aiex.cert.uc_dma_chain @x6 {
    aiex.cert.uc_dma_bd @e6, 0, 600, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@x1)
      aiex.cert.uc_dma_write_des_sync(@x2)
      aiex.cert.uc_dma_write_des_sync(@x3)
      aiex.cert.uc_dma_write_des_sync(@x4)
      aiex.cert.uc_dma_write_des_sync(@x5)
      aiex.cert.uc_dma_write_des_sync(@x6)
    }
  }
}

// -----

// On AIE4 all three pushes merge on one page even though the descriptors
// and payloads alone exceed the old 8000-byte merge limit.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@f3)
// CHECK-NEXT: }
// CHECK-NOT: aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @g1 : memref<1000xi32> = dense<1>
  memref.global "private" constant @g2 : memref<979xi32> = dense<2>
  memref.global "private" constant @g3 : memref<10xi32> = dense<3>
  aiex.cert.uc_dma_chain @f1 {
    aiex.cert.uc_dma_bd @g1, 0, 1000, false
  }
  aiex.cert.uc_dma_chain @f2 {
    aiex.cert.uc_dma_bd @g2, 0, 979, false
  }
  aiex.cert.uc_dma_chain @f3 {
    aiex.cert.uc_dma_bd @g3, 0, 10, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@f1)
      aiex.cert.uc_dma_write_des_sync(@f2)
      aiex.cert.uc_dma_write_des_sync(@f3)
    }
  }
}
