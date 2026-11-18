//===- bad_region_bd_pool_aie4.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --split-input-file %s

// Region-form aie.dma programs are held to the same AIE4 BD pool rules as
// block-form ones.

// Shim MM2S 2 draws from the upper bank, ids 16-31.
aie.device(npu3) {
  %t = aie.tile(0, 0)
  %t_l0 = aie.lock(%t, 0) {init = 1 : i32}
  %t_l1 = aie.lock(%t, 1) {init = 0 : i32}
  %buf = aie.external_buffer : memref<256xi32>
  // expected-error@+1 {{'aie.shim_dma' op bd_id 3 is not accessible from channel (MM2S, 2), whose BD pool spans ids 16 to 31}}
  %d = aie.shim_dma(%t) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 2) [{
      // expected-note@+2 {{this BD}}
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256) {bd_id = 3 : i32}
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.end
  }
}

// -----

// A pinned next_bd_id is checked against the channel's pool too.
aie.device(npu3) {
  %t = aie.tile(0, 0)
  %t_l0 = aie.lock(%t, 0) {init = 1 : i32}
  %t_l1 = aie.lock(%t, 1) {init = 0 : i32}
  %buf = aie.external_buffer : memref<256xi32>
  // expected-error@+1 {{'aie.shim_dma' op next_bd_id 1 is not accessible from channel (MM2S, 2), whose BD pool spans ids 16 to 31}}
  %d = aie.shim_dma(%t) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 2) [{
      // expected-note@+2 {{this BD}}
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256) {bd_id = 16 : i32, next_bd_id = 1 : i32}
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.end
  }
}

// -----

// Memtile channels have 16 private BDs; 17 regions overflow.
aie.device(npu3) {
  %t = aie.tile(0, 1)
  %t_l0 = aie.lock(%t, 0) {init = 1 : i32}
  %t_l1 = aie.lock(%t, 1) {init = 0 : i32}
  %buf = aie.buffer(%t) : memref<256xi32>
  // expected-error@+1 {{'aie.memtile_dma' op BD pool for channel (MM2S, 0) exceeds limit of 16 BDs}}
  %d = aie.memtile_dma(%t) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 0) [{
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      // expected-note@+2 {{no space for this BD}}
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.end
  }
}

// -----

// Shim MM2S 0 and 1 share BDs 0-15, so their regions are counted together.
aie.device(npu3) {
  %t = aie.tile(0, 0)
  %t_l0 = aie.lock(%t, 0) {init = 1 : i32}
  %t_l1 = aie.lock(%t, 1) {init = 0 : i32}
  %buf = aie.external_buffer : memref<256xi32>
  // expected-error@+1 {{'aie.shim_dma' op BD pool for channel (MM2S, 1) exceeds limit of 16 BDs}}
  %d = aie.shim_dma(%t) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 0) [{
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.dma(MM2S, 1) [{
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      // expected-note@+2 {{no space for this BD}}
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.end
  }
}

// -----

// Valid: pinned ids inside the channel's pool, and a full 16-BD memtile pool.
aie.device(npu3) {
  %t = aie.tile(0, 0)
  %t_l0 = aie.lock(%t, 0) {init = 1 : i32}
  %t_l1 = aie.lock(%t, 1) {init = 0 : i32}
  %m = aie.tile(0, 1)
  %m_l0 = aie.lock(%m, 0) {init = 1 : i32}
  %m_l1 = aie.lock(%m, 1) {init = 0 : i32}
  %buf = aie.external_buffer : memref<256xi32>
  %mbuf = aie.buffer(%m) : memref<256xi32>
  %d = aie.shim_dma(%t) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 2) [{
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256) {bd_id = 17 : i32, next_bd_id = 18 : i32}
      aie.use_lock(%t_l1, Release, %c1)
    }, {
      aie.use_lock(%t_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<256xi32> offset = 0 len = 256) {bd_id = 18 : i32, next_bd_id = 17 : i32}
      aie.use_lock(%t_l1, Release, %c1)
    }]
    aie.end
  }
  %md = aie.memtile_dma(%m) {
    %c1 = arith.constant 1 : i32
    aie.dma(MM2S, 0) [{
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }, {
      aie.use_lock(%m_l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%mbuf : memref<256xi32> offset = 0 len = 256)
      aie.use_lock(%m_l1, Release, %c1)
    }]
    aie.end
  }
}
