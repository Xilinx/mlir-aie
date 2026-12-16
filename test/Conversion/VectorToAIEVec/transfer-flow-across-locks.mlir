//===- transfer-flow-across-locks.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" -split-input-file | FileCheck %s

// A core's lock ops are accesses of the buffers its DMAs read and write at
// them. @out is sent (MM2S): the write before the core hands it over stays,
// though written again after; a read after the hand-over takes the value
// written (the DMA only read it). @in is received (S2MM): a read after the
// hand-over reads it. @acc no DMA uses: the write overwritten across the
// locks goes, and the read across them takes the value written.

// CHECK-LABEL: @with_dmas
// CHECK-DAG: %[[OUT:.*]] = aie.buffer({{.*}}) {sym_name = "out"}
// CHECK-DAG: %[[IN:.*]] = aie.buffer({{.*}}) {sym_name = "in"}
// CHECK-DAG: %[[ACC:.*]] = aie.buffer({{.*}}) {sym_name = "acc"}
// CHECK: aie.core
// CHECK-DAG: %[[A:.*]] = arith.constant dense<1.000000e+00>
// CHECK-DAG: %[[B:.*]] = arith.constant dense<2.000000e+00>
// CHECK-DAG: %[[C:.*]] = arith.constant dense<3.000000e+00>
// CHECK: vector.transfer_write %[[A]], %[[OUT]][%{{.*}}]
// CHECK-NOT: vector.transfer_write %[[A]], %[[ACC]]
// CHECK: aie.use_lock
// CHECK: aie.use_lock
// CHECK: vector.transfer_write %[[B]], %[[OUT]][
// CHECK: vector.transfer_write %[[B]], %[[ACC]][
// CHECK: vector.transfer_write %[[C]], %[[IN]][
// CHECK: aie.use_lock
// CHECK: aie.use_lock
// CHECK: %[[R:.*]] = vector.transfer_read %[[IN]]
// CHECK: vector.transfer_write %[[R]], %[[OUT]][
// CHECK: vector.transfer_write %[[B]], %[[OUT]][
// CHECK: vector.transfer_write %[[B]], %[[OUT]][
// CHECK: aie.end
module {
  aie.device(npu2) @with_dmas {
    %t = aie.tile(0, 2)
    %out = aie.buffer(%t) {sym_name = "out"} : memref<64xf32>
    %in = aie.buffer(%t) {sym_name = "in"} : memref<16xf32>
    %acc = aie.buffer(%t) {sym_name = "acc"} : memref<16xf32>
    %out_free = aie.lock(%t, 0) {init = 1 : i32}
    %out_full = aie.lock(%t, 1) {init = 0 : i32}
    %in_free = aie.lock(%t, 2) {init = 1 : i32}
    %in_full = aie.lock(%t, 3) {init = 0 : i32}
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c48 = arith.constant 48 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      %c = arith.constant dense<3.0> : vector<16xf32>
      %pad = arith.constant 0.0 : f32
      aie.use_lock(%out_free, AcquireGreaterEqual, %c1)
      vector.transfer_write %a, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      vector.transfer_write %a, %acc[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%out_full, Release, %c1)
      aie.use_lock(%out_free, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      vector.transfer_write %b, %acc[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      vector.transfer_write %c, %in[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%in_free, Release, %c1)
      aie.use_lock(%in_full, AcquireGreaterEqual, %c1)
      %r = vector.transfer_read %in[%c0], %pad {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
      vector.transfer_write %r, %out[%c16] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      %s = vector.transfer_read %acc[%c0], %pad {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
      vector.transfer_write %s, %out[%c32] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      %o = vector.transfer_read %out[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<16xf32>
      vector.transfer_write %o, %out[%c48] {in_bounds = [true]} : vector<16xf32>, memref<64xf32>
      aie.use_lock(%out_full, Release, %c1)
      aie.end
    }
    %mem = aie.mem(%t) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%out_full, AcquireGreaterEqual, %one)
      aie.dma_bd(%out : memref<64xf32> offset = 0 len = 64)
      aie.use_lock(%out_free, Release, %one)
      aie.next_bd ^bb1
    ^bb2:
      %1 = aie.dma_start(S2MM, 0, ^bb3, ^bb4)
    ^bb3:
      aie.use_lock(%in_free, AcquireGreaterEqual, %one)
      aie.dma_bd(%in : memref<16xf32> offset = 0 len = 16)
      aie.use_lock(%in_full, Release, %one)
      aie.next_bd ^bb3
    ^bb4:
      aie.end
    }
  }
}

// -----

// A function holding no lock is optimized as before: the write overwritten
// unread goes.

// CHECK-LABEL: func.func @no_locks
// CHECK: vector.transfer_write
// CHECK-NOT: vector.transfer_write
func.func @no_locks(%m: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %a = arith.constant dense<1.0> : vector<16xf32>
  %b = arith.constant dense<2.0> : vector<16xf32>
  vector.transfer_write %a, %m[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
  vector.transfer_write %b, %m[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
  return
}

// -----

// A lock another core also uses may guard any buffer: across it, @acc's first
// write stays and the read is not forwarded.

// CHECK-LABEL: @shared_lock
// CHECK: %[[ACC:.*]] = aie.buffer({{.*}}) {sym_name = "acc"}
// CHECK: aie.core
// CHECK: vector.transfer_write %{{.*}}, %[[ACC]][
// CHECK: aie.use_lock
// CHECK: aie.use_lock
// CHECK: vector.transfer_write %{{.*}}, %[[ACC]][
// CHECK: aie.use_lock
// CHECK: aie.use_lock
// CHECK: %[[R:.*]] = vector.transfer_read %[[ACC]]
// CHECK: vector.transfer_write %[[R]],
// CHECK: aie.end
module {
  aie.device(npu2) @shared_lock {
    %t = aie.tile(0, 2)
    %t2 = aie.tile(0, 3)
    %acc = aie.buffer(%t) {sym_name = "acc"} : memref<16xf32>
    %res = aie.buffer(%t) {sym_name = "res"} : memref<16xf32>
    %sem = aie.lock(%t, 0) {init = 0 : i32}
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      %pad = arith.constant 0.0 : f32
      vector.transfer_write %a, %acc[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%sem, Release, %c1)
      aie.use_lock(%sem, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %acc[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%sem, Release, %c1)
      aie.use_lock(%sem, AcquireGreaterEqual, %c1)
      %r = vector.transfer_read %acc[%c0], %pad {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
      vector.transfer_write %r, %res[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.end
    }
    %core2 = aie.core(%t2) {
      %c1 = arith.constant 1 : i32
      aie.use_lock(%sem, AcquireGreaterEqual, %c1)
      aie.use_lock(%sem, Release, %c1)
      aie.end
    }
  }
}

// -----

// Locks this analysis cannot attribute to one buffer may guard any of them.
// In each case the core writes @buf, hands it over at a lock, and writes it
// again: the first write stays. @aie4_chain: an AIE4 descriptor chain that
// acquires on its first descriptor and releases on its last, so the locks
// also guard @buf in the middle one.

// CHECK-LABEL: @aie4_chain
// CHECK: %[[BUF:.*]] = aie.buffer({{.*}}) {sym_name = "buf"}
// CHECK: aie.core
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
// CHECK: aie.use_lock
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
module {
  aie.device(npu3) @aie4_chain {
    %t = aie.tile(0, 2)
    %first = aie.buffer(%t) {sym_name = "first"} : memref<16xf32>
    %buf = aie.buffer(%t) {sym_name = "buf"} : memref<16xf32>
    %last = aie.buffer(%t) {sym_name = "last"} : memref<16xf32>
    %free = aie.lock(%t, 0) {init = 1 : i32}
    %full = aie.lock(%t, 1) {init = 0 : i32}
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %a, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.end
    }
    %mem = aie.mem(%t) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb4)
    ^bb1:
      aie.use_lock(%full, AcquireGreaterEqual, %one)
      aie.dma_bd(%first : memref<16xf32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.dma_bd(%buf : memref<16xf32> offset = 0 len = 16)
      aie.next_bd ^bb3
    ^bb3:
      aie.dma_bd(%last : memref<16xf32> offset = 0 len = 16)
      aie.use_lock(%free, Release, %one)
      aie.next_bd ^bb1
    ^bb4:
      aie.end
    }
  }
}

// -----

// The descriptors that send @buf are configured at run time.

// CHECK-LABEL: @task_for
// CHECK: %[[BUF:.*]] = aie.buffer({{.*}}) {sym_name = "buf"}
// CHECK: aie.core
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
// CHECK: aie.use_lock
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
module {
  aie.device(npu2) @task_for {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {sym_name = "buf"} : memref<16xf32>
    %free = aie.lock(%t, 0) {init = 1 : i32}
    %full = aie.lock(%t, 1) {init = 0 : i32}
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %a, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.end
    }
    aie.route_endpoint @buf_out(%t) DMA
    aie.runtime_sequence() {
      %task = aiex.dma_configure_task_for @buf_out {
        %one = arith.constant 1 : i32
        aie.use_lock(%full, AcquireGreaterEqual, %one)
        aie.dma_bd(%buf : memref<16xf32> offset = 0 len = 16)
        aie.use_lock(%free, Release, %one)
        aie.end
      }
      aiex.dma_start_task(%task)
      aiex.dma_free_task(%task)
    }
  }
}

// -----

// The hand-over is in a function the core calls, which takes the locks as
// arguments.

// CHECK-LABEL: @lock_in_func
// CHECK: func.func @step
// CHECK: vector.transfer_write
// CHECK: aie.use_lock
// CHECK: aie.use_lock
// CHECK: vector.transfer_write
module {
  aie.device(npu2) @lock_in_func {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {sym_name = "buf"} : memref<16xf32>
    %free = aie.lock(%t, 0) {init = 1 : i32}
    %full = aie.lock(%t, 1) {init = 0 : i32}
    func.func @step(%m: memref<16xf32>, %lfree: index, %lfull: index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      vector.transfer_write %a, %m[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%lfull, Release, %c1)
      aie.use_lock(%lfree, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %m[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      return
    }
    %core = aie.core(%t) {
      %c1 = arith.constant 1 : i32
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      func.call @step(%buf, %free, %full) : (memref<16xf32>, index, index) -> ()
      aie.use_lock(%full, Release, %c1)
      aie.end
    }
    %mem = aie.mem(%t) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%full, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xf32> offset = 0 len = 16)
      aie.use_lock(%free, Release, %one)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
  }
}

// -----

// The core's locks are localized to numeric ids.

// CHECK-LABEL: @localized
// CHECK: %[[BUF:.*]] = aie.buffer({{.*}}) {sym_name = "buf"}
// CHECK: aie.core
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
// CHECK: aie.use_lock
// CHECK: vector.transfer_write %{{.*}}, %[[BUF]][
module {
  aie.device(npu2) @localized {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {sym_name = "buf"} : memref<16xf32>
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %free = arith.constant 48 : index
      %full = arith.constant 49 : index
      %c1 = arith.constant 1 : i32
      %a = arith.constant dense<1.0> : vector<16xf32>
      %b = arith.constant dense<2.0> : vector<16xf32>
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %a, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.use_lock(%free, AcquireGreaterEqual, %c1)
      vector.transfer_write %b, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      aie.use_lock(%full, Release, %c1)
      aie.end
    }
  }
}
