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
// Costs: page header 32, START_JOB 8, END_JOB 4, write32 12, nop 4. The single
// uc_dma_write_des_sync costs 4, plus 16 for its BD and 4 per payload word
// (1900 words, 7600 bytes), 7620 in all.

// RUN: aie-opt -cert-legalize-pages="fill-pages=true" --split-input-file %s | FileCheck %s

// Case 1, interior cut. With the enqueue and k writes the earlier page costs
// 7660 + 12k + 4. k = 28 prices 7996 without END_JOB and 8000 with it, so it
// does not fit; k = 27 does.

// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c)
// CHECK-NEXT:      aiex.cert.write32(1048580, 1)
// CHECK:           aiex.cert.write32(1048684, 27)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.write32(1048688, 28)
// CHECK-NEXT:      aiex.cert.write32(1048692, 29)
// CHECK:           aiex.cert.write32(1048736, 40)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @payload : memref<1900xi32> = dense<0>
  aiex.cert.uc_dma_chain @c {
    aiex.cert.uc_dma_bd @payload, 0, 1900, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.write32(1048580, 1)
      aiex.cert.write32(1048584, 2)
      aiex.cert.write32(1048588, 3)
      aiex.cert.write32(1048592, 4)
      aiex.cert.write32(1048596, 5)
      aiex.cert.write32(1048600, 6)
      aiex.cert.write32(1048604, 7)
      aiex.cert.write32(1048608, 8)
      aiex.cert.write32(1048612, 9)
      aiex.cert.write32(1048616, 10)
      aiex.cert.write32(1048620, 11)
      aiex.cert.write32(1048624, 12)
      aiex.cert.write32(1048628, 13)
      aiex.cert.write32(1048632, 14)
      aiex.cert.write32(1048636, 15)
      aiex.cert.write32(1048640, 16)
      aiex.cert.write32(1048644, 17)
      aiex.cert.write32(1048648, 18)
      aiex.cert.write32(1048652, 19)
      aiex.cert.write32(1048656, 20)
      aiex.cert.write32(1048660, 21)
      aiex.cert.write32(1048664, 22)
      aiex.cert.write32(1048668, 23)
      aiex.cert.write32(1048672, 24)
      aiex.cert.write32(1048676, 25)
      aiex.cert.write32(1048680, 26)
      aiex.cert.write32(1048684, 27)
      aiex.cert.write32(1048688, 28)
      aiex.cert.write32(1048692, 29)
      aiex.cert.write32(1048696, 30)
      aiex.cert.write32(1048700, 31)
      aiex.cert.write32(1048704, 32)
      aiex.cert.write32(1048708, 33)
      aiex.cert.write32(1048712, 34)
      aiex.cert.write32(1048716, 35)
      aiex.cert.write32(1048720, 36)
      aiex.cert.write32(1048724, 37)
      aiex.cert.write32(1048728, 38)
      aiex.cert.write32(1048732, 39)
      aiex.cert.write32(1048736, 40)
    }
  }
}

// -----

// Case 2, cut between jobs. Job 1 (the enqueue, 27 writes and two nops) with
// the page header, START_JOB and END_JOB costs 7996, so it fits a page of its
// own and job 2 moves whole to the next page. Leaving job 2's START_JOB on the
// earlier page would price this cut at 8004 and split job 1 instead.

// CHECK:       aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync(@c)
// CHECK:           aiex.cert.write32(1048684, 27)
// CHECK-NEXT:      aiex.cert.nop
// CHECK-NEXT:      aiex.cert.nop
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  aiex.cert.page {
// CHECK-NEXT:    aiex.cert.job
// CHECK-NEXT:      aiex.cert.write32(1048976, 100)
// CHECK:           aiex.cert.write32(1048988, 103)
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:   aiex.cert.page
aie.device(npu3) {
  memref.global "private" constant @payload : memref<1900xi32> = dense<0>
  aiex.cert.uc_dma_chain @c {
    aiex.cert.uc_dma_bd @payload, 0, 1900, false
  }
  aiex.cert.page {
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@c)
      aiex.cert.write32(1048580, 1)
      aiex.cert.write32(1048584, 2)
      aiex.cert.write32(1048588, 3)
      aiex.cert.write32(1048592, 4)
      aiex.cert.write32(1048596, 5)
      aiex.cert.write32(1048600, 6)
      aiex.cert.write32(1048604, 7)
      aiex.cert.write32(1048608, 8)
      aiex.cert.write32(1048612, 9)
      aiex.cert.write32(1048616, 10)
      aiex.cert.write32(1048620, 11)
      aiex.cert.write32(1048624, 12)
      aiex.cert.write32(1048628, 13)
      aiex.cert.write32(1048632, 14)
      aiex.cert.write32(1048636, 15)
      aiex.cert.write32(1048640, 16)
      aiex.cert.write32(1048644, 17)
      aiex.cert.write32(1048648, 18)
      aiex.cert.write32(1048652, 19)
      aiex.cert.write32(1048656, 20)
      aiex.cert.write32(1048660, 21)
      aiex.cert.write32(1048664, 22)
      aiex.cert.write32(1048668, 23)
      aiex.cert.write32(1048672, 24)
      aiex.cert.write32(1048676, 25)
      aiex.cert.write32(1048680, 26)
      aiex.cert.write32(1048684, 27)
      aiex.cert.nop
      aiex.cert.nop
    }
    aiex.cert.job(2) {
      aiex.cert.write32(1048976, 100)
      aiex.cert.write32(1048980, 101)
      aiex.cert.write32(1048984, 102)
      aiex.cert.write32(1048988, 103)
    }
  }
}
