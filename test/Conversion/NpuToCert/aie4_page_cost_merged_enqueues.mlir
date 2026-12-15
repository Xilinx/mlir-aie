//===- aie4_page_cost_merged_enqueues.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 the page splitter prices consecutive uc_dma_write_des_sync enqueues
// as the merge after splitting emits them: one instruction per run.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" %s | FileCheck %s

// 32 (header) + 12 (job) + 4 (merged enqueue) + 32 (two BDs) +
// 1979 * 4 (shared payload) = 7996 bytes. Charging both enqueues would
// reach the 8000-byte split threshold.
// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c1)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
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
      aiex.cert.uc_dma_write_des_sync(@c1)
    }
  }
}
