//===- aie4_config_ucdma_multicolumn.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Repeated in-line resets and configurations stay on uC 0. A worker waiting
// at a barrier during the preceding run can trigger firmware hang detection.
// RUN: aie-opt --aie-npu-to-cert %s | FileCheck %s --implicit-check-not=remote_barrier --implicit-check-not=attach_to_group

// Both configurations write lock 0 of tiles (0, 2) and (2, 2) via DMA.
// CHECK: aiex.cert.uc_dma_bd @[[A:config_[0-9]+]], 7004160, 1,
// CHECK: aiex.cert.uc_dma_bd @[[B:config_[0-9]+]], 74113024, 1,
// CHECK: aiex.cert.uc_dma_bd @[[A]], 7004160, 1,
// CHECK: aiex.cert.uc_dma_bd @[[B]], 74113024, 1,
// CHECK-DAG: memref.global "private" constant @[[A]] : memref<1xi32> = dense<11>
// CHECK-DAG: memref.global "private" constant @[[B]] : memref<1xi32> = dense<13>

// Each reset polls Core_Control in all three columns in the same job.
// CHECK: aiex.cert.job(
// CHECK: aiex.cert.maskpoll32(6959104, 3, 2)
// CHECK: aiex.cert.maskpoll32(40513536, 3, 2)
// CHECK: aiex.cert.maskpoll32(74067968, 3, 2)
// CHECK: aiex.cert.maskpoll32(6959104, 3, 2)
// CHECK: aiex.cert.maskpoll32(40513536, 3, 2)
// CHECK: aiex.cert.maskpoll32(74067968, 3, 2)
// CHECK-NOT: aiex.cert.job(

module {
  aie.device(npu3) @cfg {
    %t0 = aie.tile(0, 2)
    %t2 = aie.tile(2, 2)
    %l0 = aie.lock(%t0, 0) {init = 11 : i32}
    %l2 = aie.lock(%t2, 0) {init = 13 : i32}
  }
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @cfg
      aiex.npu.write_reset
      aiex.npu.write_config @cfg
    }
  }
}
