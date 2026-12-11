//===- aie4_page_cost_merged_enqueues.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 the page splitter prices consecutive uc_dma_write_des_sync enqueues
// as the merge after splitting emits them: one instruction per run.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" %s | FileCheck %s

// 20 enqueues of one-BD chains over one shared 1900-word payload. Merged, the
// page costs 32 (header) + 8 + 4 (START_JOB, END_JOB) + 4 (one enqueue) +
// 20 * 16 (BDs) + 7600 (payload) = 7968 bytes and fits; priced as 20
// enqueues it would be 8044 and be split.
// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c19)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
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
    aiex.cert.page {
      aiex.cert.job(1) {
        aiex.cert.uc_dma_write_des_sync(@c0)
        aiex.cert.uc_dma_write_des_sync(@c1)
        aiex.cert.uc_dma_write_des_sync(@c2)
        aiex.cert.uc_dma_write_des_sync(@c3)
        aiex.cert.uc_dma_write_des_sync(@c4)
        aiex.cert.uc_dma_write_des_sync(@c5)
        aiex.cert.uc_dma_write_des_sync(@c6)
        aiex.cert.uc_dma_write_des_sync(@c7)
        aiex.cert.uc_dma_write_des_sync(@c8)
        aiex.cert.uc_dma_write_des_sync(@c9)
        aiex.cert.uc_dma_write_des_sync(@c10)
        aiex.cert.uc_dma_write_des_sync(@c11)
        aiex.cert.uc_dma_write_des_sync(@c12)
        aiex.cert.uc_dma_write_des_sync(@c13)
        aiex.cert.uc_dma_write_des_sync(@c14)
        aiex.cert.uc_dma_write_des_sync(@c15)
        aiex.cert.uc_dma_write_des_sync(@c16)
        aiex.cert.uc_dma_write_des_sync(@c17)
        aiex.cert.uc_dma_write_des_sync(@c18)
        aiex.cert.uc_dma_write_des_sync(@c19)
      }
    }
  }
}
