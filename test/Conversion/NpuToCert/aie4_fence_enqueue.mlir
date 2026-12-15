//===- aie4_fence_enqueue.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An enqueue marked `fence` starts a new chain: cert-legalize-pages never merges
// it into the enqueue before it, and a fence an earlier enqueue carried
// survives that enqueue being merged into a later one.

// RUN: rm -rf aie4_fence_enqueue_prj && split-file %s aie4_fence_enqueue_prj
// RUN: aie-opt -cert-legalize-pages aie4_fence_enqueue_prj/merge.mlir | FileCheck %s --check-prefix=MERGE
// RUN: aie-opt -cert-legalize-pages=fill-pages=true aie4_fence_enqueue_prj/cost.mlir | FileCheck %s --check-prefix=COST

// @a stays alone, @b is fenced, and @c and @d merge into @b's enqueue, which
// keeps the fence: it is the last op of the job and holds @b, @c and @d.
// MERGE:      aiex.cert.uc_dma_chain @[[A:[a-z0-9_]+]] {
// MERGE-NEXT:   aiex.cert.uc_dma_bd @p, 0, 1, false
// MERGE-NEXT: }
// MERGE:      aiex.cert.uc_dma_chain @[[BCD:[a-z0-9_]+]] {
// MERGE-NEXT:   aiex.cert.uc_dma_bd @p, 4, 1, true
// MERGE-NEXT:   aiex.cert.uc_dma_bd @p, 8, 1, true
// MERGE-NEXT:   aiex.cert.uc_dma_bd @p, 12, 1, false
// MERGE-NEXT: }
// MERGE:      aiex.cert.job(1) {
// MERGE-NEXT:   aiex.cert.uc_dma_write_des_sync(@[[A]])
// MERGE-NEXT:   aiex.cert.uc_dma_write_des_sync(@[[BCD]]) {fence}
// MERGE-NEXT: }
//--- merge.mlir
module {
  aie.device(npu3) {
    memref.global "private" constant @p : memref<1xi32> = dense<0>
    aiex.cert.uc_dma_chain @a {
      aiex.cert.uc_dma_bd @p, 0, 1, false
    }
    aiex.cert.uc_dma_chain @b {
      aiex.cert.uc_dma_bd @p, 4, 1, false
    }
    aiex.cert.uc_dma_chain @c {
      aiex.cert.uc_dma_bd @p, 8, 1, false
    }
    aiex.cert.uc_dma_chain @d {
      aiex.cert.uc_dma_bd @p, 12, 1, false
    }
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@a)
      aiex.cert.uc_dma_write_des_sync(@b) {fence}
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.uc_dma_write_des_sync(@d)
    }
  }
}

// The same two chains as in aie4_page_cost_merged_enqueues.mlir cost
// 7996 bytes merged. The fence adds one 4-byte enqueue, reaching the
// 8000-byte split threshold.
// COST:      aiex.cert.page {
// COST:        aiex.cert.uc_dma_write_des_sync(@c0)
// COST:      aiex.cert.page {
// COST:        aiex.cert.uc_dma_write_des_sync(@c1) {fence}
// COST-NOT:  aiex.cert.page {
//--- cost.mlir
aie.device(npu3) {
  memref.global "private" constant @shared : memref<1979xi32> = dense<0>
  aiex.cert.uc_dma_chain @c0 {
    aiex.cert.uc_dma_bd @shared, 0, 1979, false
  }
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @shared, 16, 1979, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c0)
      aiex.cert.uc_dma_write_des_sync(@c1) {fence}
    }
  }
}
