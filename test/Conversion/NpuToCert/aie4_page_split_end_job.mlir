//===- aie4_page_split_end_job.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 a candidate cut is priced as the earlier page will be after the
// split: an interior cut adds an END_JOB (4 bytes), a cut between jobs drops the
// later job's START_JOB (8 bytes). It fits only if strictly under 8000 bytes,
// the split trigger's own test, so the earlier page is not split again.
//
// The header (32), job (8 + 4), enqueue (4), BD (16) and
// payload (1978 * 4) total 7976 bytes before any writes or nops.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" --split-input-file %s | FileCheck %s

// Case 1, interior cut. Two 12-byte writes would cost 7996 bytes without
// END_JOB and 8000 with it. Only the first write fits.

// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c)
// CHECK-NEXT:      aiex.cert.write32(1048580, 1)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.write32(1048584, 2)
// CHECK-NEXT:      aiex.cert.write32(1048588, 3)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @payload : memref<1978xi32> = dense<0>
  aiex.cert.uc_dma_chain @c {
    aiex.cert.uc_dma_bd @payload, 0, 1978, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.write32(1048580, 1)
      aiex.cert.write32(1048584, 2)
      aiex.cert.write32(1048588, 3)
    }
  }
}

// -----

// Case 2, cut between jobs. Job 1 (the enqueue, one write and two nops) with
// the page header, START_JOB and END_JOB costs 7996, so it fits a page of its
// own and job 2 moves whole to the next page. Leaving job 2's START_JOB on the
// earlier page would price this cut at 8004 and split job 1 instead.

// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c)
// CHECK-NEXT:      aiex.cert.write32(1048580, 1)
// CHECK-NEXT:      aiex.cert.nop
// CHECK-NEXT:      aiex.cert.nop
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.write32(1048976, 100)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @payload : memref<1978xi32> = dense<0>
  aiex.cert.uc_dma_chain @c {
    aiex.cert.uc_dma_bd @payload, 0, 1978, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.write32(1048580, 1)
      aiex.cert.nop
      aiex.cert.nop
    }
    aiex.cert.job(2) {
      aiex.cert.write32(1048976, 100)
    }
  }
}
