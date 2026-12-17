//===- entry_payload_name.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -aie-npu-to-cert="device-name=config_0" %s | FileCheck %s

// A generated payload never takes the entry's name, which names the entry's
// configuration section: the payload of the write of 43 is not @config_0.

// CHECK-LABEL: aie.device(npu3) @config_0
// CHECK: aiex.cert.uc_dma_bd @[[DATA:config_[1-9][0-9]*]], 4096, 1, false
// CHECK: memref.global "private" constant @[[DATA]] : memref<1xi32> = dense<43>
// CHECK: aiex.cert.section @config_0
module {
  aie.device(npu3) @config_0 {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 43 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
    }
  }
}
