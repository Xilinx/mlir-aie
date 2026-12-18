//===- bad-private-pool.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-lower-dynamic-bd-pool --verify-diagnostics %s

// The runtime pool is keyed by BD id range, not by channel, so it cannot keep
// the private BD pools of the two ControlMM2S channels of a tile apart. Their
// BDs need a bd_id from a sequence without runtime control flow.

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @ctrl(%arg0: memref<1024xi32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %n step %c1 {
      // expected-error@+1 {{cannot draw buffer descriptor IDs for a ControlMM2S channel from the runtime pool}}
      %t = aiex.dma_configure_task(%shim, ControlMM2S, 1) {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}

// -----

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @trace(%arg0: memref<1024xi32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %n step %c1 {
      // expected-error@+1 {{cannot draw buffer descriptor IDs for a TraceS2MM channel from the runtime pool}}
      %t = aiex.dma_configure_task(%shim, TraceS2MM, 0) {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
      aiex.dma_free_task(%t)
    }
  }
}
