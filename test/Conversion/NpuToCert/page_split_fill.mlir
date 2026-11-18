//===- page_split_fill.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// cert-legalize-pages cuts an oversized page about in half by default. With
// fill-pages it cuts where the earlier page is as full as fits, so the page
// becomes as few pages as possible. The policy is the option's alone: both
// targets below behave the same way.

// RUN: aie-opt -cert-legalize-pages --split-input-file %s | FileCheck %s --check-prefix=HALF
// RUN: aie-opt -cert-legalize-pages="fill-pages=true" --split-input-file %s | FileCheck %s --check-prefix=FILL

// Six one-op jobs of about 2.4 KB each. Halving makes three pages of two jobs;
// filling makes two pages of three.

// HALF-LABEL: aie.device(npu3)
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(1)
// HALF: aiex.cert.job(2)
// HALF-NOT: aiex.cert.job
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(3)
// HALF: aiex.cert.job(4)
// HALF-NOT: aiex.cert.job
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(5)
// HALF: aiex.cert.job(6)
// HALF-NOT: aiex.cert.page

// FILL-LABEL: aie.device(npu3)
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(1)
// FILL: aiex.cert.job(2)
// FILL: aiex.cert.job(3)
// FILL-NOT: aiex.cert.job
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(4)
// FILL: aiex.cert.job(5)
// FILL: aiex.cert.job(6)
// FILL-NOT: aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @d1 : memref<600xi32> = dense<1>
  memref.global "private" constant @d2 : memref<600xi32> = dense<2>
  memref.global "private" constant @d3 : memref<600xi32> = dense<3>
  memref.global "private" constant @d4 : memref<600xi32> = dense<4>
  memref.global "private" constant @d5 : memref<600xi32> = dense<5>
  memref.global "private" constant @d6 : memref<600xi32> = dense<6>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 600, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 600, false
  }
  aiex.cert.uc_dma_chain @c3 {
    aiex.cert.uc_dma_bd @d3, 0, 600, false
  }
  aiex.cert.uc_dma_chain @c4 {
    aiex.cert.uc_dma_bd @d4, 0, 600, false
  }
  aiex.cert.uc_dma_chain @c5 {
    aiex.cert.uc_dma_bd @d5, 0, 600, false
  }
  aiex.cert.uc_dma_chain @c6 {
    aiex.cert.uc_dma_bd @d6, 0, 600, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@c2)
    }
    aiex.cert.job(3) {
      aiex.cert.uc_dma_write_des_sync(@c3)
    }
    aiex.cert.job(4) {
      aiex.cert.uc_dma_write_des_sync(@c4)
    }
    aiex.cert.job(5) {
      aiex.cert.uc_dma_write_des_sync(@c5)
    }
    aiex.cert.job(6) {
      aiex.cert.uc_dma_write_des_sync(@c6)
    }
  }
}

// -----

// One job of six such ops is cut inside the job; a cut continues job 1 as the
// next job id on the next page. Halving cuts it into three pieces of two
// ops; filling into two pieces of three. Afterwards the consecutive pushes on
// each page merge into one chain, named after the last of them.

// HALF-LABEL: aie.device(xcve3858)
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(1)
// HALF-NEXT: aiex.cert.uc_dma_write_des_sync(@x2)
// HALF-NEXT: }
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(2)
// HALF-NEXT: aiex.cert.uc_dma_write_des_sync(@x4)
// HALF-NEXT: }
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(3)
// HALF-NEXT: aiex.cert.uc_dma_write_des_sync(@x6)
// HALF-NEXT: }
// HALF-NOT: aiex.cert.page

// FILL-LABEL: aie.device(xcve3858)
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(1)
// FILL-NEXT: aiex.cert.uc_dma_write_des_sync(@x3)
// FILL-NEXT: }
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(2)
// FILL-NEXT: aiex.cert.uc_dma_write_des_sync(@x6)
// FILL-NEXT: }
// FILL-NOT: aiex.cert.page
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

// Filling counts what the earlier page will hold, END_JOB included. Cutting
// before @f3 would leave a page of @f1 and @f2 that is itself at the split
// threshold, to be cut again into three pages. So @f1 goes alone, and @f2 and
// @f3 share the next page (their pushes merge into one chain named @f3).
// Halving cuts there too.

// HALF-LABEL: aie.device(npu3)
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(1)
// HALF-NEXT: aiex.cert.uc_dma_write_des_sync(@f1)
// HALF-NEXT: }
// HALF: aiex.cert.page
// HALF-NEXT: aiex.cert.job(2)
// HALF-NEXT: aiex.cert.uc_dma_write_des_sync(@f3)
// HALF-NEXT: }
// HALF-NOT: aiex.cert.page

// FILL-LABEL: aie.device(npu3)
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(1)
// FILL-NEXT: aiex.cert.uc_dma_write_des_sync(@f1)
// FILL-NEXT: }
// FILL: aiex.cert.page
// FILL-NEXT: aiex.cert.job(2)
// FILL-NEXT: aiex.cert.uc_dma_write_des_sync(@f3)
// FILL-NEXT: }
// FILL-NOT: aiex.cert.page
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
