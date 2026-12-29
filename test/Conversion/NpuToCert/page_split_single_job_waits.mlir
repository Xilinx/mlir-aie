// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt -cert-legalize-pages --split-input-file %s | FileCheck %s

// With a single job on the page, a page boundary orders the two halves as
// program order already does. TCT counts and remote barrier slots belong to
// the microcontroller, not the job, so an oversized job that waits on them is
// split like a configuration stream.

// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 6, 1)
// CHECK-NEXT: aiex.cert.remote_barrier(rb0, 1)
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@c2)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 7, 1)
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @d1 : memref<1300xi32> = dense<0>
  memref.global "private" constant @d2 : memref<1300xi32> = dense<0>
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @d1, 0, 1300, false
  }
  aiex.cert.uc_dma_chain @c2 {
    aiex.cert.uc_dma_bd @d2, 0, 1300, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c1)
      aiex.cert.wait_tcts(0, 6, 1)
      aiex.cert.remote_barrier(rb0, 1)
      aiex.cert.uc_dma_write_des_sync(@c2)
      aiex.cert.wait_tcts(0, 7, 1)
    }
  }
}
