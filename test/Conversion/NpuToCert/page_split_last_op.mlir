//===- page_split_last_op.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s | FileCheck %s

// Preserve the instruction order when the expensive push is last.
// CHECK: aiex.cert.page
// CHECK: aiex.cert.job(1)
// CHECK: aiex.cert.uc_dma_write_des_sync(@last_small)
// CHECK-NOT: @last_fat
// CHECK: aiex.cert.page
// CHECK: aiex.cert.job(2)
// CHECK: aiex.cert.uc_dma_write_des_sync(@last_fat)
aie.device(xcve3858) {
  memref.global "private" constant @last_small_data : memref<900xi32> = dense<0>
  memref.global "private" constant @last_fat_data : memref<1200xi32> = dense<0>
  aiex.cert.uc_dma_chain @last_small {
    aiex.cert.uc_dma_bd @last_small_data, 0, 900, false
  }
  aiex.cert.uc_dma_chain @last_fat {
    aiex.cert.uc_dma_bd @last_fat_data, 0, 1200, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@last_small)
      aiex.cert.uc_dma_write_des_sync(@last_fat)
    }
  }
}

// -----

// Preserve the instruction order when the expensive push is first.
// CHECK: aiex.cert.page
// CHECK: aiex.cert.job(1)
// CHECK: aiex.cert.uc_dma_write_des_sync(@first_fat)
// CHECK-NOT: @first_small
// CHECK: aiex.cert.page
// CHECK: aiex.cert.job(2)
// CHECK: aiex.cert.uc_dma_write_des_sync(@first_small)
aie.device(xcve3858) {
  memref.global "private" constant @first_fat_data : memref<1200xi32> = dense<0>
  memref.global "private" constant @first_small_data : memref<900xi32> = dense<0>
  aiex.cert.uc_dma_chain @first_fat {
    aiex.cert.uc_dma_bd @first_fat_data, 0, 1200, false
  }
  aiex.cert.uc_dma_chain @first_small {
    aiex.cert.uc_dma_bd @first_small_data, 0, 900, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@first_fat)
      aiex.cert.uc_dma_write_des_sync(@first_small)
    }
  }
}

// -----

// Keep cooperative jobs together even when one of them can be divided.
aie.device(xcve3858) {
  memref.global "private" constant @mj_small_data : memref<900xi32> = dense<0>
  memref.global "private" constant @mj_fat_data : memref<1200xi32> = dense<0>
  aiex.cert.uc_dma_chain @mj_small {
    aiex.cert.uc_dma_bd @mj_small_data, 0, 900, false
  }
  aiex.cert.uc_dma_chain @mj_fat {
    aiex.cert.uc_dma_bd @mj_fat_data, 0, 1200, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@mj_small)
      aiex.cert.uc_dma_write_des_sync(@mj_fat)
    }
    aiex.cert.job(2) {
      aiex.cert.maskwrite32(6959104, 0, 1)
      aiex.cert.maskwrite32(6999568, 2, 2)
    }
  }
}

// -----

// Keep cooperative jobs together even when one of them can be divided.
aie.device(xcve3858) {
  memref.global "private" constant @alone_a_data : memref<450xi32> = dense<0>
  memref.global "private" constant @alone_b_data : memref<450xi32> = dense<0>
  memref.global "private" constant @alone_fat_data : memref<1200xi32> = dense<0>
  aiex.cert.uc_dma_chain @alone_a {
    aiex.cert.uc_dma_bd @alone_a_data, 0, 450, false
  }
  aiex.cert.uc_dma_chain @alone_b {
    aiex.cert.uc_dma_bd @alone_b_data, 0, 450, false
  }
  aiex.cert.uc_dma_chain @alone_fat {
    aiex.cert.uc_dma_bd @alone_fat_data, 0, 1200, false
  }
  // expected-error@+1 {{insert explicit page boundaries to preserve cooperation between jobs}}
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@alone_a)
      aiex.cert.uc_dma_write_des_sync(@alone_b)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@alone_fat)
    }
  }
}
