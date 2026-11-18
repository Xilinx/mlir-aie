//===- lower_stream_aie4.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 stream intrinsic names and types. The write width selects the put
// intrinsic; the read width selects get.ss (1024 bits) or getl.wss (512 bits),
// which take the input stream index. Invalid accesses are rejected by the
// verifier: see lower_stream_aie4_invalid.mlir.

// RUN: aie-opt --aie-standard-lowering --split-input-file %s | FileCheck %s

// CHECK-LABEL: aie4_put_stream
// CHECK: %[[VAL:.*]] = arith.constant 16 : i32
// CHECK: %[[LAST:.*]] = arith.constant 0 : i32
// CHECK: call @llvm.aie4.put.ms(%[[VAL]], %[[LAST]]) : (i32, i32) -> ()
// CHECK-NOT: llvm.aie2p.
module @aie4_put_stream {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  aie.core(%t02) {
    %c0 = arith.constant 0 : i32
    %val = arith.constant 16 : i32
    aie.put_stream(%c0 : i32, %val : i32)
    aie.end
  }
 }
}

// -----

// CHECK-LABEL: aie4_put_stream_vectors
// CHECK: %[[V8:.*]] = arith.constant dense<1> : vector<8xi32>
// CHECK: %[[V16:.*]] = arith.constant dense<2> : vector<16xi32>
// CHECK: %[[LAST8:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @llvm.aie4.put.ms.v8(%[[V8]], %[[LAST8]]) : (vector<8xi32>, i32) -> ()
// CHECK: %[[LAST16:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @llvm.aie4.put.ms.v16(%[[V16]], %[[LAST16]]) : (vector<16xi32>, i32) -> ()
module @aie4_put_stream_vectors {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  aie.core(%t02) {
    %c0 = arith.constant 0 : i32
    %v8 = arith.constant dense<1> : vector<8xi32>
    %v16 = arith.constant dense<2> : vector<16xi32>
    aie.put_stream(%c0 : i32, %v8 : vector<8xi32>)
    aie.put_stream(%c0 : i32, %v16 : vector<16xi32>)
    aie.end
  }
 }
}

// -----

// Both read widths, and the stream index extended or truncated to i32.
// CHECK-LABEL: aie4_get_stream
// CHECK: %[[C0:.*]] = arith.constant 0 : i32
// CHECK: call @llvm.aie4.get.ss(%[[C0]]) : (i32) -> vector<32xi32>
// CHECK: %[[C1:.*]] = arith.constant 1 : i8
// CHECK: %[[EXT:.*]] = arith.extui %[[C1]] : i8 to i32
// CHECK: call @llvm.aie4.getl.wss(%[[EXT]]) : (i32) -> vector<16xi32>
// CHECK: %[[C1W:.*]] = arith.constant 1 : i64
// CHECK: %[[TRUNC:.*]] = arith.trunci %[[C1W]] : i64 to i32
// CHECK: call @llvm.aie4.getl.wss(%[[TRUNC]]) : (i32) -> vector<16xi32>
// CHECK-NOT: llvm.aie2p.
module @aie4_get_stream {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  aie.core(%t02) {
    %c0 = arith.constant 0 : i32
    %0 = aie.get_stream(%c0 : i32) : vector<32xi32>
    %c1 = arith.constant 1 : i8
    %1 = aie.get_stream(%c1 : i8) : vector<16xi32>
    %c1w = arith.constant 1 : i64
    %2 = aie.get_stream(%c1w : i64) : vector<16xi32>
    aie.end
  }
 }
}
