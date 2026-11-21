//===- cert_verify_ucdma_barrier.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A cert.remote_barrier tells the other uCs that this uC's writes are done, so
// a transfer started with cert.uc_dma_write_des must be awaited before it.

// RUN: aie-opt --aie-cert-verify --split-input-file --verify-diagnostics %s

// Positive: the transfer is awaited first.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<1xi32> = dense<1>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @data, 0x1000, 1, false
  }
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(3, @chain)
      aiex.cert.wait_uc_dma(3)
      aiex.cert.remote_barrier(rb1, 0x1)
    }
  }
}

// -----

// Positive: a synchronous transfer needs no wait.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<1xi32> = dense<1>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @data, 0x1000, 1, false
  }
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain)
      aiex.cert.remote_barrier(rb1, 0x1)
    }
  }
}

// -----

// Negative: the transfer is still outstanding at the barrier.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<1xi32> = dense<1>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @data, 0x1000, 1, false
  }
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(3, @chain)
      // expected-error@+1 {{uC-DMA transfer started with cert.uc_dma_write_des is not awaited before cert.remote_barrier}}
      aiex.cert.remote_barrier(rb1, 0x1)
      aiex.cert.wait_uc_dma(3)
    }
  }
}

// -----

// Negative: the first transfer's handle is overwritten by a second, so it can
// no longer be awaited.
aie.device(xcve3858) {
  memref.global "private" constant @data : memref<1xi32> = dense<1>
  aiex.cert.uc_dma_chain @chain {
    aiex.cert.uc_dma_bd @data, 0x1000, 1, false
  }
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des(3, @chain)
      aiex.cert.uc_dma_write_des(3, @chain)
      aiex.cert.wait_uc_dma(3)
      // expected-error@+1 {{uC-DMA transfer started with cert.uc_dma_write_des is not awaited before cert.remote_barrier}}
      aiex.cert.remote_barrier(rb1, 0x1)
    }
  }
}
