//===- page_split_order.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages %s | FileCheck %s

// A fitting page retains both pushes and the wait in the same job.
// CHECK: aiex.cert.job(1)
// CHECK: aiex.cert.uc_dma_write_des_sync(@c1)
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.uc_dma_write_des_sync(@c2)
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.wait_tcts(0, 6, 1)
// CHECK-NOT: aiex.cert.page
module {
  aie.device(xcve3858) {
    memref.global "private" constant @c1data : memref<900xi32> = dense<0>
    memref.global "private" constant @c2data : memref<1100xi32> = dense<0>

    aiex.cert.uc_dma_chain @c1 {
      aiex.cert.uc_dma_bd @c1data, 0, 900, false
    }
    aiex.cert.uc_dma_chain @c2 {
      aiex.cert.uc_dma_bd @c2data, 0, 1100, false
    }

    aiex.cert.page {
      aiex.cert.job(1) {
        aiex.cert.uc_dma_write_des_sync(@c1)
        aiex.cert.uc_dma_write_des_sync(@c2)
        aiex.cert.wait_tcts(0, 6, 1)
      }
    }
  }
}
