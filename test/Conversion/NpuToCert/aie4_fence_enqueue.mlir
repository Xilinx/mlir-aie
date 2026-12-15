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

// The page cost model prices a fenced enqueue as an instruction of its own. 20
// one-BD enqueues over one 1900-word payload cost 32 (header) + 8 + 4
// (START_JOB, END_JOB) + 4 per priced enqueue + 20 * 16 (BDs) + 7600 (payload)
// bytes: 7968 merged into one (it fits the 8000-byte page, see
// aie4_page_cost_merged_enqueues.mlir), 8044 with all 20 priced. Every enqueue
// but the first is a fence here, so all 20 are priced and the job is split.
// Pages are filled as aiecc fills them (fill-pages=true).
// COST:      aiex.cert.page {
// COST:      aiex.cert.page {
// COST-NOT:  aiex.cert.page {
//--- cost.mlir
module {
  aie.device(npu3) {
    memref.global "private" constant @shared : memref<1900xi32> = dense<0>
    aiex.cert.uc_dma_chain @c0 {
      aiex.cert.uc_dma_bd @shared, 0, 1900, false
    }
    aiex.cert.uc_dma_chain @c1 {
      aiex.cert.uc_dma_bd @shared, 16, 1900, false
    }
    aiex.cert.uc_dma_chain @c2 {
      aiex.cert.uc_dma_bd @shared, 32, 1900, false
    }
    aiex.cert.uc_dma_chain @c3 {
      aiex.cert.uc_dma_bd @shared, 48, 1900, false
    }
    aiex.cert.uc_dma_chain @c4 {
      aiex.cert.uc_dma_bd @shared, 64, 1900, false
    }
    aiex.cert.uc_dma_chain @c5 {
      aiex.cert.uc_dma_bd @shared, 80, 1900, false
    }
    aiex.cert.uc_dma_chain @c6 {
      aiex.cert.uc_dma_bd @shared, 96, 1900, false
    }
    aiex.cert.uc_dma_chain @c7 {
      aiex.cert.uc_dma_bd @shared, 112, 1900, false
    }
    aiex.cert.uc_dma_chain @c8 {
      aiex.cert.uc_dma_bd @shared, 128, 1900, false
    }
    aiex.cert.uc_dma_chain @c9 {
      aiex.cert.uc_dma_bd @shared, 144, 1900, false
    }
    aiex.cert.uc_dma_chain @c10 {
      aiex.cert.uc_dma_bd @shared, 160, 1900, false
    }
    aiex.cert.uc_dma_chain @c11 {
      aiex.cert.uc_dma_bd @shared, 176, 1900, false
    }
    aiex.cert.uc_dma_chain @c12 {
      aiex.cert.uc_dma_bd @shared, 192, 1900, false
    }
    aiex.cert.uc_dma_chain @c13 {
      aiex.cert.uc_dma_bd @shared, 208, 1900, false
    }
    aiex.cert.uc_dma_chain @c14 {
      aiex.cert.uc_dma_bd @shared, 224, 1900, false
    }
    aiex.cert.uc_dma_chain @c15 {
      aiex.cert.uc_dma_bd @shared, 240, 1900, false
    }
    aiex.cert.uc_dma_chain @c16 {
      aiex.cert.uc_dma_bd @shared, 256, 1900, false
    }
    aiex.cert.uc_dma_chain @c17 {
      aiex.cert.uc_dma_bd @shared, 272, 1900, false
    }
    aiex.cert.uc_dma_chain @c18 {
      aiex.cert.uc_dma_bd @shared, 288, 1900, false
    }
    aiex.cert.uc_dma_chain @c19 {
      aiex.cert.uc_dma_bd @shared, 304, 1900, false
    }
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c0)
      aiex.cert.uc_dma_write_des_sync(@c1) {fence}
      aiex.cert.uc_dma_write_des_sync(@c2) {fence}
      aiex.cert.uc_dma_write_des_sync(@c3) {fence}
      aiex.cert.uc_dma_write_des_sync(@c4) {fence}
      aiex.cert.uc_dma_write_des_sync(@c5) {fence}
      aiex.cert.uc_dma_write_des_sync(@c6) {fence}
      aiex.cert.uc_dma_write_des_sync(@c7) {fence}
      aiex.cert.uc_dma_write_des_sync(@c8) {fence}
      aiex.cert.uc_dma_write_des_sync(@c9) {fence}
      aiex.cert.uc_dma_write_des_sync(@c10) {fence}
      aiex.cert.uc_dma_write_des_sync(@c11) {fence}
      aiex.cert.uc_dma_write_des_sync(@c12) {fence}
      aiex.cert.uc_dma_write_des_sync(@c13) {fence}
      aiex.cert.uc_dma_write_des_sync(@c14) {fence}
      aiex.cert.uc_dma_write_des_sync(@c15) {fence}
      aiex.cert.uc_dma_write_des_sync(@c16) {fence}
      aiex.cert.uc_dma_write_des_sync(@c17) {fence}
      aiex.cert.uc_dma_write_des_sync(@c18) {fence}
      aiex.cert.uc_dma_write_des_sync(@c19) {fence}
    }
  }
}
