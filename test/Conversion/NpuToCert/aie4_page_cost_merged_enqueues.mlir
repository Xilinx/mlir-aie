//===- aie4_page_cost_merged_enqueues.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 the page splitter prices consecutive uc_dma_write_des_sync enqueues
// as the merge after splitting emits them: one instruction per run.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" %s | FileCheck %s

// Job overhead, write32, one enqueue and EOF occupy exactly 32 bytes.
// With the 16-byte header, two BDs and 2028 shared words this is 8192
// bytes. A second enqueue would push the aligned data start ahead 16 bytes.
// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.write32(1048580, 1)
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c1)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @shared : memref<2028xi32> = dense<0>
  aiex.cert.uc_dma_chain @c0 {
    aiex.cert.uc_dma_bd @shared, 0, 2028, false
  }
  aiex.cert.uc_dma_chain @c1 {
    aiex.cert.uc_dma_bd @shared, 16, 2028, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.write32(1048580, 1)
      aiex.cert.uc_dma_write_des_sync(@c0)
      aiex.cert.uc_dma_write_des_sync(@c1)
    }
  }
}
