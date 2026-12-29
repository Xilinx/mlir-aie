// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-translate %s -mlir-to-llvmir | FileCheck %s

// CHECK-LABEL: define <16 x i32> @bf16_to_int
llvm.func @bf16_to_int(%x : vector<16xbf16>, %shift : i32) -> vector<16xi32> {
  // CHECK: call <16 x i32> @llvm.aie2p.v16bf16.to.v16i32(<16 x bfloat> %{{[0-9]+}}, i32 %{{[0-9]+}})
  %0 = "xllvm.intr.aie2p.v16bf16.to.v16i32"(%x, %shift) : (vector<16xbf16>, i32) -> vector<16xi32>
  llvm.return %0 : vector<16xi32>
}

// CHECK-LABEL: define <8 x i32> @lookup
llvm.func @lookup(%ptrs : vector<8xi32>) -> vector<8xi32> {
  // CHECK: call <8 x i32> @llvm.aie2p.load.4x64.lo(<8 x i32> %{{[0-9]+}})
  // CHECK: call <8 x i32> @llvm.aie2p.load.4x64.hi(<8 x i32> %{{[0-9]+}})
  %0 = "xllvm.intr.aie2p.load.4x64.lo"(%ptrs) : (vector<8xi32>) -> vector<8xi32>
  %1 = "xllvm.intr.aie2p.load.4x64.hi"(%ptrs) : (vector<8xi32>) -> vector<8xi32>
  %2 = llvm.add %0, %1 : vector<8xi32>
  llvm.return %2 : vector<8xi32>
}

// CHECK-LABEL: define <8 x i32> @lookup16
llvm.func @lookup16(%ptrs : vector<8xi32>) -> vector<8xi32> {
  // CHECK: call <8 x i32> @llvm.aie2p.load.4x16.lo(<8 x i32> %{{[0-9]+}})
  // CHECK: call <8 x i32> @llvm.aie2p.load.4x16.hi(<8 x i32> %{{[0-9]+}})
  %0 = "xllvm.intr.aie2p.load.4x16.lo"(%ptrs) : (vector<8xi32>) -> vector<8xi32>
  %1 = "xllvm.intr.aie2p.load.4x16.hi"(%ptrs) : (vector<8xi32>) -> vector<8xi32>
  %2 = llvm.add %0, %1 : vector<8xi32>
  llvm.return %2 : vector<8xi32>
}
