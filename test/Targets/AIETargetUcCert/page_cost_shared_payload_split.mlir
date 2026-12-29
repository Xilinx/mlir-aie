// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu
// RUN: mkdir -p page_cost_shared_payload_split
// RUN: not aie-opt -cert-legalize-pages %s 2>&1 | FileCheck %s --check-prefix=LEGAL
// RUN: aie-translate -aie-cert-to-asm %s -o page_cost_shared_payload_split/cert.asm
// RUN: %aiebu_asm -t aie2ps -c page_cost_shared_payload_split/cert.asm -o page_cost_shared_payload_split/cert.elf
// RUN: llvm-objdump -h page_cost_shared_payload_split/cert.elf | FileCheck %s --check-prefix=ELF

// AIEBU charges @q to each independent job. At 1012 words the page is exactly
// 8192 bytes; one word more and AIEBU moves job 2 to a page of its own, away
// from the token job 1 waits for. Legalization rejects the page instead.
// LEGAL: error: cert.page is an estimated 8200 bytes, over the 8192-byte microcontroller page limit; insert explicit page boundaries
// ELF: .ctrltext.0.0
// ELF: .ctrltext.0.1
// ELF-NOT: .ctrltext.0.2
aie.device(xcve3858) {
  memref.global "private" constant @q : memref<1013xi32> = dense<0>
  aiex.cert.uc_dma_chain @q1 { aiex.cert.uc_dma_bd @q, 0, 1013, false }
  aiex.cert.uc_dma_chain @q2 { aiex.cert.uc_dma_bd @q, 0, 1013, false }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.wait_tcts(0, 0, 1)
      aiex.cert.uc_dma_write_des_sync(@q1)
    }
    aiex.cert.job(2) {
      aiex.cert.uc_dma_write_des_sync(@q2)
    }
  }
}
