//===- aie4_page_split_end_job.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -cert-legalize-pages %s | FileCheck %s

// Each push needs a separate page. On page two the job, enqueue, write32
// and EOF use 32 bytes. With the header, BD and 2032 words this is exactly
// 8192 bytes. The nop forces another 16 bytes of alignment. Omitting either
// END_JOB or the enqueue (mergeable only before the cut) would hide the spill.

// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@a)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@b)
// CHECK-NEXT:      aiex.cert.write32(1048580, 1)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.nop
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @payload : memref<2032xi32> = dense<0>
  aiex.cert.uc_dma_chain @a {
    aiex.cert.uc_dma_bd @payload, 0, 2032, false
  }
  aiex.cert.uc_dma_chain @b {
    aiex.cert.uc_dma_bd @payload, 16, 2032, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@a)
      aiex.cert.uc_dma_write_des_sync(@b)
      aiex.cert.write32(1048580, 1)
      aiex.cert.nop
    }
  }
}
