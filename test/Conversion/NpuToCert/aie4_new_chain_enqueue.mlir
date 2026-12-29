//===- aie4_new_chain_enqueue.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An enqueue marked `new_chain` starts a new chain: cert-legalize-pages never
// merges it into the enqueue before it, and a `new_chain` an earlier enqueue
// carried survives that enqueue being merged into a later one.

// RUN: rm -rf aie4_new_chain_enqueue_prj && split-file %s aie4_new_chain_enqueue_prj
// RUN: aie-opt -cert-legalize-pages aie4_new_chain_enqueue_prj/merge.mlir | FileCheck %s --check-prefix=MERGE
// RUN: aie-opt -cert-legalize-pages=fill-pages=true aie4_new_chain_enqueue_prj/cost.mlir | FileCheck %s --check-prefix=COST

// @a stays alone, @b is `new_chain`, and @c and @d merge into @b's enqueue,
// which keeps `new_chain`: it is the last op of the job and holds @b, @c and
// @d.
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
// MERGE-NEXT:   aiex.cert.uc_dma_write_des_sync(@[[BCD]]) {new_chain}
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
      aiex.cert.uc_dma_write_des_sync(@b) {new_chain}
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.uc_dma_write_des_sync(@d)
    }
  }
}

// The same two chains as in aie4_page_cost_merged_enqueues.mlir cost
// 8192 bytes merged. The extra enqueue forces another 16 bytes of aligned
// code, so the second chain must move to its own page.
// COST:      aiex.cert.page {
// COST:        aiex.cert.write32(1048580, 1)
// COST-NEXT:   aiex.cert.uc_dma_write_des_sync(@c0)
// COST:      aiex.cert.page {
// COST:        aiex.cert.uc_dma_write_des_sync(@c1) {new_chain}
// COST-NOT:  aiex.cert.page {
//--- cost.mlir
aie.device(npu3) {
  memref.global "private" constant @shared : memref<2028xi32> = dense<0>
  aiex.cert.uc_dma_chain @c0 {
    aiex.cert.uc_dma_bd @shared, 0, 2028, false
  }
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @shared, 16, 2028, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.write32(1048580, 1)
      aiex.cert.uc_dma_write_des_sync(@c0)
      aiex.cert.uc_dma_write_des_sync(@c1) {new_chain}
    }
  }
}
