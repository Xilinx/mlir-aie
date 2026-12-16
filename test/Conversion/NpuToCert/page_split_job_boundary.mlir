//===- page_split_job_boundary.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s

// Two individually fitting jobs still share a scheduling scope.
aie.device(xcve3858) {
  memref.global "private" constant @jb_d1 : memref<1200xi32> = dense<0>
  memref.global "private" constant @jb_d2 : memref<1200xi32> = dense<1>
  aiex.cert.uc_dma_chain @jb_c1 {
    aiex.cert.uc_dma_bd @jb_d1, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @jb_c2 {
    aiex.cert.uc_dma_bd @jb_d2, 0, 1200, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@jb_c1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@jb_c2)
    }
  }
}

// -----

// Four smaller jobs exceed the limit only in combination.
aie.device(xcve3858) {
  memref.global "private" constant @sum_d1 : memref<600xi32> = dense<0>
  memref.global "private" constant @sum_d2 : memref<600xi32> = dense<1>
  memref.global "private" constant @sum_d3 : memref<600xi32> = dense<2>
  memref.global "private" constant @sum_d4 : memref<600xi32> = dense<3>
  aiex.cert.uc_dma_chain @sum_c1 {
    aiex.cert.uc_dma_bd @sum_d1, 0, 600, false
  }
  aiex.cert.uc_dma_chain @sum_c2 {
    aiex.cert.uc_dma_bd @sum_d2, 0, 600, false
  }
  aiex.cert.uc_dma_chain @sum_c3 {
    aiex.cert.uc_dma_bd @sum_d3, 0, 600, false
  }
  aiex.cert.uc_dma_chain @sum_c4 {
    aiex.cert.uc_dma_bd @sum_d4, 0, 600, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@sum_c1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@sum_c2)
    }
    aiex.cert.job(3) {
      aiex.cert.uc_dma_write_des_sync(@sum_c3)
    }
    aiex.cert.job(4) {
      aiex.cert.uc_dma_write_des_sync(@sum_c4)
    }
  }
}

// -----

// An interior cut in the first job would also delay the second job.
aie.device(xcve3858) {
  memref.global "private" constant @def_dt : memref<50xi32> = dense<0>
  memref.global "private" constant @def_d1 : memref<1200xi32> = dense<0>
  memref.global "private" constant @def_d2 : memref<1200xi32> = dense<1>
  aiex.cert.uc_dma_chain @def_tiny {
    aiex.cert.uc_dma_bd @def_dt, 0, 50, false
  }
  aiex.cert.uc_dma_chain @def_c1 {
    aiex.cert.uc_dma_bd @def_d1, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @def_c2 {
    aiex.cert.uc_dma_bd @def_d2, 0, 1200, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@def_tiny)
      aiex.cert.uc_dma_write_des_sync(@def_c1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@def_c2)
    }
  }
}

// -----

// Keeping the barrier participants together would still serialize job 1.
aie.device(xcve3858) {
  memref.global "private" constant @bar_da : memref<800xi32> = dense<0>
  memref.global "private" constant @bar_db : memref<800xi32> = dense<1>
  memref.global "private" constant @bar_dc : memref<800xi32> = dense<2>
  aiex.cert.uc_dma_chain @bar_ca {
    aiex.cert.uc_dma_bd @bar_da, 0, 800, false
  }
  aiex.cert.uc_dma_chain @bar_cb {
    aiex.cert.uc_dma_bd @bar_db, 0, 800, false
  }
  aiex.cert.uc_dma_chain @bar_cc {
    aiex.cert.uc_dma_bd @bar_dc, 0, 800, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@bar_ca)
    }
    aiex.cert.job(2) {
      aiex.cert.local_barrier(lb0, 2)
      aiex.cert.uc_dma_write_des_sync(@bar_cb)
    }
    aiex.cert.job(3) {
      aiex.cert.uc_dma_write_des_sync(@bar_cc)
      aiex.cert.local_barrier(lb0, 2)
    }
  }
}
