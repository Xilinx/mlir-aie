//===- aie4_core_lowering.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 core ops lower to llvm.aie4.* intrinsics, never to the AIE2P ones.
// Streams, cascades and events have their own tests: lower_stream_aie4.mlir,
// lower_cascade_put_get_aie4.mlir and lower_event.mlir.

// RUN: aie-opt --aie-localize-locks --aie-standard-lowering --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: module @intrinsics attributes {llvm.target_triple = "aie4"}
// CHECK-DAG: func.func private @debug_i32(i32)
// CHECK-DAG: func.func private @llvm.aie4.event(i32)
// CHECK-DAG: func.func private @llvm.aie4.acquire(i32, i32)
// CHECK-DAG: func.func private @llvm.aie4.release(i32, i32)
// CHECK-DAG: func.func private @llvm.aie4.put.ms(i32, i32)
// CHECK-DAG: func.func private @llvm.aie4.put.ms.v8(vector<8xi32>, i32)
// CHECK-DAG: func.func private @llvm.aie4.put.ms.v16(vector<16xi32>, i32)
// CHECK-DAG: func.func private @llvm.aie4.get.ss(i32) -> vector<32xi32>
// CHECK-DAG: func.func private @llvm.aie4.getl.wss(i32) -> vector<16xi32>
// CHECK-DAG: func.func private @llvm.aie4.mcd.write.vec(vector<16xi32>, i32)
// CHECK-DAG: func.func private @llvm.aie4.scd.read.vec(i32) -> vector<16xi32>
// CHECK-NOT: llvm.aie2
// CHECK-LABEL: func.func @core_0_2()
module @intrinsics {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %c = aie.core(%tile) {
      aie.end
    }
  }
}

// -----

// Acquire-greater-equal is a negated value, as on AIE2.
// CHECK-LABEL: module @locks
// CHECK: func.func @core_0_2()
// CHECK: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[ID0:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[NEG:.*]] = arith.subi %[[ZERO]], %[[C1]] : i32
// CHECK: call @llvm.aie4.acquire(%[[ID0]], %[[NEG]]) : (i32, i32) -> ()
// CHECK: %[[ID1:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK: call @llvm.aie4.acquire(%[[ID1]], %[[C1]]) : (i32, i32) -> ()
// CHECK: %[[ID2:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK: call @llvm.aie4.release(%[[ID2]], %[[C1]]) : (i32, i32) -> ()
// CHECK: %[[V:.*]] = arith.constant 7 : i32
// CHECK: call @debug_i32(%[[V]]) : (i32) -> ()
// CHECK: return
// CHECK-NOT: llvm.aie2p
module @locks {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %l0 = aie.lock(%tile, 0) {init = 1 : i32}
    %l1 = aie.lock(%tile, 1) {init = 0 : i32}
    %c = aie.core(%tile) {
      %c1 = arith.constant 1 : i32
      aie.use_lock(%l0, AcquireGreaterEqual, %c1)
      aie.use_lock(%l1, Acquire, %c1)
      aie.use_lock(%l1, Release, %c1)
      %v = arith.constant 7 : i32
      aie.debug(%v : i32)
      aie.end
    }
  }
}

// -----

// A lock used in a function the core calls lowers too.
// CHECK-LABEL: module @lock_in_func
// CHECK: func.func private @kernel(%[[ARG:.*]]: index) {
// CHECK:   %[[ID:.*]] = arith.index_cast %[[ARG]] : index to i32
// CHECK:   call @llvm.aie4.release(%[[ID]], %{{.*}}) : (i32, i32) -> ()
// CHECK: func.func @core_0_2()
// CHECK:   call @kernel
module @lock_in_func {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 3)
    func.func private @kernel(%lock : index) {
      %c1 = arith.constant 1 : i32
      aie.use_lock(%lock, Release, %c1)
      return
    }
    %c = aie.core(%tile) {
      func.call @kernel(%l) : (index) -> ()
      aie.end
    }
  }
}

// -----

// Locks in DMA regions need no intrinsic and are erased with their region.
// CHECK-LABEL: module @dma_lock
// CHECK: func.func @core_0_2()
// CHECK-NOT: aie.use_lock
module @dma_lock {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 0) {init = 1 : i32}
    %buf = aie.buffer(%tile) {sym_name = "buf"} : memref<16xi32>
    %m = aie.mem(%tile) {
      %s = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      %c1 = arith.constant 1 : i32
      aie.use_lock(%l, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%l, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %c = aie.core(%tile) {
      aie.end
    }
  }
}

// -----

// AIE4 has its own rounding and saturation control registers, which this
// lowering does not set, so a core that relies on them is diagnosed.
module @srs {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    // expected-error@+2 {{'aie.core' op needs the rounding and saturation modes set for aievec.srs or bf16 matmul, which has no lowering for AIE4}}
    // expected-error@+1 {{failed to legalize operation 'aie.core' that was explicitly marked illegal}}
    %c = aie.core(%tile) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }
  }
}

// -----

// The same holds for an aievec.srs in a function the core calls.
module @srs_in_callee {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    func.func private @kernel() {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 : vector<16xf32>, i32, vector<16xbf16>
      return
    }
    // expected-error@+2 {{'aie.core' op needs the rounding and saturation modes set for aievec.srs or bf16 matmul, which has no lowering for AIE4}}
    // expected-error@+1 {{failed to legalize operation 'aie.core' that was explicitly marked illegal}}
    %c = aie.core(%tile) {
      func.call @kernel() : () -> ()
      aie.end
    }
  }
}
