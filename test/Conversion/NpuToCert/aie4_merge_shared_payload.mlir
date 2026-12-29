//===- aie4_merge_shared_payload.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 two consecutive enqueues on one page always merge: the page already
// fits, and a merge only removes an instruction. Here the two BDs share one
// 1500-word payload, laid down once on the page; summing the payload per BD
// would count it twice and refuse the merge.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" %s | FileCheck %s --implicit-check-not=@ca

// CHECK:      aiex.cert.uc_dma_chain @cb {
// CHECK-NEXT:   aiex.cert.uc_dma_bd @shared, 0, 1500, true
// CHECK-NEXT:   aiex.cert.uc_dma_bd @shared, 4096, 1500, false
// CHECK-NEXT: }
// CHECK:      aiex.cert.job(1) {
// CHECK-NEXT:   aiex.cert.uc_dma_write_des_sync(@cb)
// CHECK-NEXT: }
module {
  aie.device(npu3) {
    memref.global "private" constant @shared : memref<1500xi32> = dense<0>
    aiex.cert.uc_dma_chain @ca {
      aiex.cert.uc_dma_bd @shared, 0, 1500, false
    }
    aiex.cert.uc_dma_chain @cb {
      aiex.cert.uc_dma_bd @shared, 4096, 1500, false
    }
    aiex.cert.page {
      aiex.cert.job(1) {
        aiex.cert.uc_dma_write_des_sync(@ca)
        aiex.cert.uc_dma_write_des_sync(@cb)
      }
    }
  }
}
