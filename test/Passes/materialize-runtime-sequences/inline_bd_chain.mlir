//===- inline_bd_chain.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences %s | FileCheck %s

// A runtime sequence may start an aie.bd_chain; one inlined from another device
// brings a clone of its chain.

// CHECK-LABEL: aie.device(npu2) {
// CHECK: aie.bd_chain @send
// CHECK: aie.runtime_sequence
// CHECK: aiex.npu.load_pdi {device_ref = @cfg}
// CHECK: aiex.dma_start_bd_chain_for @send({{.*}}) : (memref<16xi32>) for @a
// CHECK-LABEL: aie.device(npu2) @cfg

module {
  aie.device(npu2) @main {
    aie.runtime_sequence @sequence(%x : memref<16xi32>) {
      aiex.configure @cfg {
        aiex.run @run(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu2) @cfg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.bd_chain @send(%buf : memref<16xi32>) {
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.end
    }
    aie.runtime_sequence @run(%y : memref<16xi32>) {
      %t = aiex.dma_start_bd_chain_for @send(%y) : (memref<16xi32>) for @a
      aiex.dma_await_task(%t)
    }
  }
}
