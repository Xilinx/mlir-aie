//===- page_split_diagnostics.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s

// A sole sequential job can be packed when it exceeds hardware capacity.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1300, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1300, false
  }
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
    aiex.cert.uc_dma_write_des_sync(@c2)
  }
}

// -----

// Compiler configuration uses the same size rule.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1300, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1300, false
  }
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
    aiex.cert.uc_dma_write_des_sync(@c2)
  } {cert.configure}
}

// -----

// Barrier operations require author-defined boundaries.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1300, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1300, false
  }
  // expected-error@+1 {{that a page split cannot carry}}
  aiex.cert.job(1) {
    aiex.cert.local_barrier(lb0, 2)
    aiex.cert.uc_dma_write_des_sync(@c1)
    aiex.cert.uc_dma_write_des_sync(@c2)
    aiex.cert.local_barrier(lb0, 2)
  }
}

// -----

// An explicit page with barriers also needs author-defined boundaries.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1300, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1300, false
  }
  // expected-error@+1 {{that a page split cannot carry}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.local_barrier(lb0, 2)
      aiex.cert.uc_dma_write_des_sync(@c1)
      aiex.cert.uc_dma_write_des_sync(@c2)
      aiex.cert.local_barrier(lb0, 2)
    }
  }
}

// -----

// An individual DMA push is larger than one page.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<2500xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 2500, false
  }
  // expected-error@+1 {{no complete configuration chunk fits}}
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
  }
}

// -----

// Two concurrent jobs cannot be moved onto sequential pages.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1200xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1200xi32> = dense<1>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1200, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
  }
  aiex.cert.job(2) {
    aiex.cert.uc_dma_write_des_sync(@c2)
  }
}

// -----

// AIEBU charges a payload to every job without a shared local barrier that
// pushes it, so this page is over the limit even though it holds one copy.
aie.device(xcve3858) {
  memref.global "private" constant @p : memref<1100xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @p, 0, 1100, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @p, 0, 1100, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.wait_tcts(0, 0, 1)
      aiex.cert.uc_dma_write_des_sync(@c1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@c2)
    }
  }
}

// -----

// A single operation at the hardware limit fits.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 2032, false
  }
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
  }
}

// -----

// The size estimate includes the job header and trailer.
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<2034xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 2034, false
  }
  // expected-error@+1 {{estimated 8200 bytes}}
  aiex.cert.job(1) {
    aiex.cert.uc_dma_write_des_sync(@c1)
  }
}

// -----

// A patch and its last consumer cannot span pages.
aie.device(xcve3858) {
  memref.global "private" constant @tA : memref<980xi32> = dense<0>
  memref.global "private" constant @tB : memref<1200xi32> = dense<0>
  aiex.cert.uc_dma_chain @chainTA {
    aiex.cert.uc_dma_bd @tA, 0, 980, false
  }
  aiex.cert.uc_dma_chain @chainTB {
    aiex.cert.uc_dma_bd @tB, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @chainTA2 {
    aiex.cert.uc_dma_bd @tA, 4096, 980, false
  }
  // expected-error@+1 {{a payload patch must stay with its DMA pushes}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.apply_offset_57(@tA, 1, 0)
      aiex.cert.uc_dma_write_des_sync(@chainTA)
      aiex.cert.write32(0x1000, 1)
      aiex.cert.uc_dma_write_des_sync(@chainTB)
      aiex.cert.apply_offset_57(@tA, 1, 2)
      aiex.cert.uc_dma_write_des_sync(@chainTA2)
    }
  }
}

// -----

// Jobs sharing a patched payload cannot be serialized implicitly.
aie.device(xcve3858) {
  memref.global "private" constant @oA : memref<1000xi32> = dense<0>
  memref.global "private" constant @oB : memref<1000xi32> = dense<0>
  memref.global "private" constant @oC : memref<1000xi32> = dense<0>
  aiex.cert.uc_dma_chain @chainOA {
    aiex.cert.uc_dma_bd @oA, 0, 1000, false
  }
  aiex.cert.uc_dma_chain @chainOB {
    aiex.cert.uc_dma_bd @oB, 0, 1000, false
  }
  aiex.cert.uc_dma_chain @chainOCA {
    aiex.cert.uc_dma_bd @oC, 0, 1000, true
    aiex.cert.uc_dma_bd @oA, 4096, 1000, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.apply_offset_57(@oA, 1, 0)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@chainOA)
    }
    aiex.cert.job(3) {
      aiex.cert.uc_dma_write_des_sync(@chainOB)
    }
    aiex.cert.job(4) {
      aiex.cert.uc_dma_write_des_sync(@chainOCA)
    }
  }
}

// -----

// Job-private register values need the same job.
aie.device(xcve3858) {
  memref.global "private" constant @rA : memref<1200xi32> = dense<0>
  memref.global "private" constant @rB : memref<1200xi32> = dense<0>
  aiex.cert.uc_dma_chain @chainRA {
    aiex.cert.uc_dma_bd @rA, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @chainRB {
    aiex.cert.uc_dma_bd @rB, 0, 1200, false
  }
  // expected-error@+1 {{uses job-private local registers r0..r7}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(1, @chainRA)
      aiex.cert.uc_dma_write_des_sync(@chainRB)
      aiex.cert.wait_uc_dma(1)
    }
  }
}
