// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu, aiebu_dump
// RUN: mkdir -p page_cost_shared_payload
// RUN: aie-opt -cert-legalize-pages %s -o page_cost_shared_payload/legal.mlir
// RUN: aie-translate -aie-cert-to-asm page_cost_shared_payload/legal.mlir -o page_cost_shared_payload/cert.asm
// RUN: %aiebu_asm -t aie2ps -c page_cost_shared_payload/cert.asm -o page_cost_shared_payload/cert.elf
// RUN: %aiebu_dump -d page_cost_shared_payload/cert.elf | FileCheck %s

// Both pages are exactly 8192 bytes as AIEBU sizes them: each group of jobs
// joined by local barriers is charged its own copy of the data it names, and
// the data starts at the next 16-byte boundary after the code. The first page
// charges @p once to the barrier-joined jobs; the second charges @q to each
// independent job. AIEBU must not split either one.
// CHECK-COUNT-2: .eop
// CHECK-NOT: .eop
aie.device(xcve3858) {
  memref.global "private" constant @p : memref<2024xi32> = dense<0>
  memref.global "private" constant @q : memref<1012xi32> = dense<0>
  aiex.cert.uc_dma_chain @p1 { aiex.cert.uc_dma_bd @p, 0, 2024, false }
  aiex.cert.uc_dma_chain @p2 { aiex.cert.uc_dma_bd @p, 0, 2024, false }
  aiex.cert.uc_dma_chain @q1 { aiex.cert.uc_dma_bd @q, 0, 1012, false }
  aiex.cert.uc_dma_chain @q2 { aiex.cert.uc_dma_bd @q, 0, 1012, false }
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
  aiex.cert.page {
    aiex.cert.job(3) {
      aiex.cert.wait_tcts(0, 0, 1)
      aiex.cert.uc_dma_write_des_sync(@q1)
    }
    aiex.cert.job(4) {
      aiex.cert.uc_dma_write_des_sync(@q2)
    }
  }
}
