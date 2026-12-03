//===- dma_channel_rearm_for_invalid.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -split-input-file -verify-diagnostics %s

module {
  aie.device(npu2) {
    aie.runtime_sequence() {
      // expected-error @+1 {{names no objectFIFO to re-arm}}
      aiex.dma_channel_rearm_for []
    }
  }
}

// -----

// A name resolving to neither an aie.objectfifo nor its re-arm binding.
module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t2 = aie.tile(0, 2)
    aie.objectfifo @of (%t0, {%t2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.shim_dma_allocation @notfifo (%t0, MM2S, 0)
    aie.runtime_sequence() {
      // expected-error @+1 {{@notfifo must reference an aie.objectfifo}}
      aiex.dma_channel_rearm_for [@of, @notfifo]
    }
  }
}

// -----

module {
  aie.device(xcvc1902) {
    %t22 = aie.tile(2, 2)
    %t23 = aie.tile(2, 3)
    aie.objectfifo @of (%t22, {%t23}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence() {
      // expected-error @+1 {{is not supported on AIE1 devices}}
      aiex.dma_channel_rearm_for [@of]
    }
  }
}

// -----

// A re-arm under a branch may not run in every call.
module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t2 = aie.tile(0, 2)
    aie.objectfifo @of (%t0, {%t2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%flag: i1) {
      scf.if %flag {
        // expected-error @+1 {{expects parent op 'aie.runtime_sequence'}}
        aiex.dma_channel_rearm_for [@of]
      }
    }
  }
}
