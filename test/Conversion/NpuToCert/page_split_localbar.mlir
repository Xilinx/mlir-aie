//===- page_split_localbar.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s

// A local barrier needs a second job, so a single-job split cannot carry it.
module {
  aie.device(xcve3858) {
    memref.global "private" constant @dataA : memref<1300xi32> = dense<0>
    memref.global "private" constant @dataB : memref<1300xi32> = dense<0>

    aiex.cert.uc_dma_chain @chainA {
      aiex.cert.uc_dma_bd @dataA, 0, 1300, false
    }
    aiex.cert.uc_dma_chain @chainB {
      aiex.cert.uc_dma_bd @dataB, 0, 1300, false
    }

    // expected-error@+1 {{that a page split cannot carry}}
    aiex.cert.page {
      aiex.cert.job(1) {
        aiex.cert.local_barrier(lb0, 2)
        aiex.cert.uc_dma_write_des_sync(@chainA)
        aiex.cert.local_barrier(lb0, 2)
        aiex.cert.uc_dma_write_des_sync(@chainB)
      }
    }
  }
}
