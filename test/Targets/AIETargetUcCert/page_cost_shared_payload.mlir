// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu
// RUN: mkdir -p page_cost_shared_payload
// RUN: aie-opt -cert-legalize-pages %s -o page_cost_shared_payload/legal.mlir
// RUN: aie-translate -aie-cert-to-asm page_cost_shared_payload/legal.mlir -o page_cost_shared_payload/cert.asm
// RUN: %aiebu_asm -t aie2ps -c page_cost_shared_payload/cert.asm -o page_cost_shared_payload/cert.elf
// RUN: llvm-objdump -h page_cost_shared_payload/cert.elf | FileCheck %s

// The page is exactly 8192 bytes as AIEBU sizes it: the jobs joined by the
// local barrier are charged @p once, and the data starts at the next 16-byte
// boundary after the code. Legalization keeps the page whole and AIEBU must
// not split it.
// CHECK: .ctrltext.0.0
// CHECK-NOT: .ctrltext.0.1
aie.device(xcve3858) {
  memref.global "private" constant @p : memref<2024xi32> = dense<0>
  aiex.cert.uc_dma_chain @p1 { aiex.cert.uc_dma_bd @p, 0, 2024, false }
  aiex.cert.uc_dma_chain @p2 { aiex.cert.uc_dma_bd @p, 0, 2024, false }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.local_barrier(lb0, 2)
      aiex.cert.uc_dma_write_des_sync(@p1)
    }
    aiex.cert.job(2) {
      aiex.cert.local_barrier(lb0, 2)
      aiex.cert.uc_dma_write_des_sync(@p2)
    }
  }
}
