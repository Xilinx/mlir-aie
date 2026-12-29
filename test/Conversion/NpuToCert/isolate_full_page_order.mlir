//===- isolate_full_page_order.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s | FileCheck %s

// Even a load alone in its job needs a dedicated page.
aie.device(xcve3858) {
  aiex.cert.section @cfg { }
  aiex.cert.page {
    // expected-error@+1 {{isolating it would serialize sibling jobs}}
    aiex.cert.job(1) { aiex.cert.load_pdi(1, @cfg) }
    aiex.cert.job(2) { aiex.cert.write32(4096, 1) }
  }
}

// -----

// Preemption has the same page requirement as a load.
aie.device(xcve3858) {
  aiex.cert.section @save { }
  aiex.cert.section @restore { }
  aiex.cert.page {
    // expected-error@+1 {{isolating it would serialize sibling jobs}}
    aiex.cert.job(1) { aiex.cert.preempt(1, @save, @restore) }
    aiex.cert.job(2) { aiex.cert.write32(4104, 2) }
  }
}

// -----

// A mixed job cannot be split while it has a sibling.
aie.device(xcve3858) {
  aiex.cert.section @cfg { }
  aiex.cert.page {
    aiex.cert.job(1) { aiex.cert.write32(4112, 3) }
    // expected-error@+1 {{isolating it would serialize sibling jobs}}
    aiex.cert.job(2) {
      aiex.cert.write32(4116, 4)
      aiex.cert.load_pdi(1, @cfg)
      aiex.cert.write32(4120, 5)
    }
  }
}

// -----

// Diagnose both full-page operations on the cooperative page.
aie.device(xcve3858) {
  aiex.cert.section @cfg { }
  aiex.cert.page {
    aiex.cert.job(1) { aiex.cert.write32(4128, 6) }
    // expected-error@+1 {{isolating it would serialize sibling jobs}}
    aiex.cert.job(2) {
      aiex.cert.write32(4132, 7)
      aiex.cert.load_pdi(1, @cfg)
      aiex.cert.write32(4136, 8)
    }
    aiex.cert.job(3) { aiex.cert.write32(4140, 9) }
    // expected-error@+1 {{isolating it would serialize sibling jobs}}
    aiex.cert.job(4) { aiex.cert.load_pdi(2, @cfg) }
    aiex.cert.job(5) { aiex.cert.write32(4144, 10) }
  }
}

// -----

// A full-page operation cannot move a patched descriptor push onto another page.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<8xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain { aiex.cert.uc_dma_bd @data, 0, 8, false }
  aiex.cert.section @cfg {}
  aiex.cert.page {
    // expected-error@+1 {{a payload patch from its DMA push}}
    aiex.cert.job(1) {
      aiex.cert.apply_offset_57(@data, 1, 0)
      aiex.cert.load_pdi(1, @cfg)
      aiex.cert.uc_dma_write_des_sync(@chain)
    }
  }
}

// -----

// An outstanding asynchronous descriptor can refer to data on this page.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<8xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain { aiex.cert.uc_dma_bd @data, 0, 8, false }
  aiex.cert.section @cfg {}
  aiex.cert.page {
    // expected-error@+1 {{cannot isolate the full-page operation across job state}}
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(0, @chain)
      aiex.cert.load_pdi(1, @cfg)
    }
  }
}

// -----

// Reusing a handle loses the first transfer even if the second one finishes.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<8xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain { aiex.cert.uc_dma_bd @data, 0, 8, false }
  aiex.cert.section @cfg {}
  aiex.cert.page {
    // expected-error@+1 {{overwritten outstanding DMA handle}}
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(0, @chain)
      aiex.cert.uc_dma_write_des(0, @chain)
      aiex.cert.wait_uc_dma(0)
      aiex.cert.load_pdi(1, @cfg)
    }
  }
}

// -----

// A single job already orders the writes around the load. Each fragment
// gets its own page, in source order.
// CHECK-LABEL: aie.device(xcve3858) @ordered
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(4096, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi(1, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(4100, 2)
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) @ordered {
  aiex.cert.section @cfg {}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.write32(4096, 1)
      aiex.cert.load_pdi(1, @cfg)
      aiex.cert.write32(4100, 2)
    }
  }
}
