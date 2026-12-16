// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s | FileCheck %s

// The record or synchronization instruction fits exactly.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.page
// CHECK: aiex.cert.uc_dma_write_des_sync(@chain)
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.save_register
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @payload : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @payload, 0, 2032, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain)
      aiex.cert.save_register(0x1000, 9)
    }
  }
}

// -----

// The write fills the code to a 16-byte boundary and the data to the hardware
// limit. The record or synchronization instruction would push the data to the
// next boundary, past the limit, so it moves to a second page. TCT counts,
// barrier slots and save records do not depend on the job, so a single job
// may be split before it.
// CHECK-LABEL: aie.device
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@chain)
// CHECK-NEXT: aiex.cert.write32(8192, 1)
// CHECK-NEXT: }
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(2)
// CHECK-NEXT: aiex.cert.save_register(4096, 9)
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @payload : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @payload, 0, 2032, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain)
      aiex.cert.write32(0x2000, 1)
      aiex.cert.save_register(0x1000, 9)
    }
  }
}

// -----

// The record or synchronization instruction fits exactly.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.page
// CHECK: aiex.cert.uc_dma_write_des_sync(@chain)
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.save_timestamps
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @payload : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @payload, 0, 2032, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain)
      aiex.cert.save_timestamps(7)
    }
  }
}

// -----

// The write fills the code to a 16-byte boundary and the data to the hardware
// limit. The record or synchronization instruction would push the data to the
// next boundary, past the limit, so it moves to a second page. TCT counts,
// barrier slots and save records do not depend on the job, so a single job
// may be split before it.
// CHECK-LABEL: aie.device
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(1)
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@chain)
// CHECK-NEXT: aiex.cert.write32(8192, 1)
// CHECK-NEXT: }
// CHECK: aiex.cert.page
// CHECK-NEXT: aiex.cert.job(2)
// CHECK-NEXT: aiex.cert.save_timestamps(7)
// CHECK-NOT: aiex.cert.page
aie.device(xcve3858) {
  memref.global "private" constant @payload : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @payload, 0, 2032, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain)
      aiex.cert.write32(0x2000, 1)
      aiex.cert.save_timestamps(7)
    }
  }
}
