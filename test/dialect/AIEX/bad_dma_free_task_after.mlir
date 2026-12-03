//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// RUN: aie-opt --verify-diagnostics --split-input-file %s

// A free's dependencies must each be awaited before it on every path, come
// from its runtime sequence, and differ from its task.

module {
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @itself() {
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      // expected-error@+1 {{lists its own task after `after`}}
      aiex.dma_free_task(%chain) after [%chain]
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @outside() {
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      // expected-error@+1 {{lists after `after` a value from outside its runtime sequence}}
      aiex.dma_free_task(%chain) after [%mem]
    }
  }
}

// -----

// Awaited only after the free.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @late(%c: memref<512xi32>) {
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%drain)
      // expected-error@+1 {{lists a task after `after` that no aiex.dma_await_task before it awaits on every path}}
      aiex.dma_free_task(%chain) after [%drain]
      aiex.dma_await_task(%drain)
    }
  }
}

// -----

// Awaited only inside an scf.if.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @branch(%c: memref<512xi32>, %flag: i1) {
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%drain)
      scf.if %flag {
        aiex.dma_await_task(%drain)
      }
      // expected-error@+1 {{lists a task after `after` that no aiex.dma_await_task before it awaits on every path}}
      aiex.dma_free_task(%chain) after [%drain]
    }
  }
}

// -----

// Awaited only inside a loop that may not run.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @loop(%c: memref<512xi32>, %n: index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      scf.for %i = %c0 to %n step %c1 {
        aiex.dma_start_task(%drain)
        aiex.dma_await_task(%drain)
      }
      // expected-error@+1 {{lists a task after `after` that no aiex.dma_await_task before it awaits on every path}}
      aiex.dma_free_task(%chain) after [%drain]
    }
  }
}

// -----

// Awaited before the scf.if holding the free: every path to it awaits.
module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "staged"} : memref<128xi32>
    aie.runtime_sequence @enclosing(%c: memref<512xi32>, %flag: i1) {
      %chain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%chain)
      %drain = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%c : memref<512xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%drain)
      aiex.dma_await_task(%drain)
      scf.if %flag {
        aiex.dma_free_task(%chain) after [%drain]
      }
    }
  }
}
