//===- aie4_page_fill_merged_enqueues.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// End to end on AIE4 partition resets: pages are priced with merged enqueues,
// and no cut leaves a page holding a single op.

// RUN: aie-opt --split-input-file --convert-aie-to-transaction --aie-npu-to-cert --cert-legalize-pages="fill-pages=true" %s | FileCheck %s

// The 2-column partition reset and the configuration fit one page.
// CHECK-LABEL: aie.device(npu3_2col)
// CHECK:       aiex.cert.section @main {
// CHECK-NEXT:    aiex.cert.page {
// CHECK-NEXT:      aiex.cert.job
// CHECK-NOT:       aiex.cert.page
// CHECK-NOT:       aiex.cert.write32
// CHECK:           aiex.cert.maskpoll32(43659264, 3, 2)
// CHECK-NEXT:      aiex.cert.uc_dma_write_des_sync
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:  }
module {
  aie.device(npu3_2col) @main {
    %tile = aie.tile(0, 1)
    %lock = aie.lock(%tile, 0) {init = 1 : i32}
  }
}

// -----

// The 3-column reset takes two pages. The first holds the polls between its
// chains; the second the rest of the reset and the configuration, merged into
// one enqueue.
// CHECK-LABEL: aie.device(npu3)
// CHECK:       aiex.cert.section @main {
// CHECK-NEXT:    aiex.cert.page {
// CHECK-NEXT:      aiex.cert.job
// CHECK-NEXT:        aiex.cert.{{[a-z_0-9]+}}
// CHECK-NEXT:        aiex.cert.{{[a-z_0-9]+}}
// CHECK:         aiex.cert.page {
// CHECK-NEXT:      aiex.cert.job
// CHECK-NEXT:        aiex.cert.uc_dma_write_des_sync
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NOT:     aiex.cert.page
module {
  aie.device(npu3) @main {
    %tile = aie.tile(0, 1)
    %lock = aie.lock(%tile, 0) {init = 1 : i32}
  }
}
