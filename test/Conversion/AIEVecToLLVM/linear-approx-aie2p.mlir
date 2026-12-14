//===- linear-approx-aie2p.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// 64 segments of 2^-2, segment 32 at x = 0. The index is x's byte offset into
// the table, x * 2^(4 - step_bits), clamped to the table around segment 32.
// Lanes address the two tables in alternating pairs, from segment 32 of each;
// two 8-lane lookups give the f32 offsets and bf16 slopes, and the result is
// the upper half of a 32-lane mac with x in the upper half.
// CHECK-LABEL: @silu
// CHECK-SAME: %[[X:[^:]*]]: vector<16xbf16>, %[[ABM:[^:]*]]: memref<256xf32>, %[[CDM:[^:]*]]: memref<256xf32>
// CHECK-DAG: %[[AB:.*]] = builtin.unrealized_conversion_cast %[[ABM]] : memref<256xf32> to !llvm.struct
// CHECK-DAG: %[[CD:.*]] = builtin.unrealized_conversion_cast %[[CDM]] : memref<256xf32> to !llvm.struct
// CHECK: %[[SH:.*]] = llvm.mlir.constant(6 : i32) : i32
// CHECK: %[[I0:.*]] = "xllvm.intr.aie2p.v16bf16.to.v16i32"(%[[X]], %[[SH]])
// CHECK: %[[LO:.*]] = llvm.mlir.constant(dense<-512> : vector<16xi32>)
// CHECK: %[[MX:.*]] = "xllvm.intr.aie2p.vmax.lt32"(%[[I0]], %[[LO]], %{{.*}})
// CHECK: %[[I1:.*]] = llvm.extractvalue %[[MX]][0]
// CHECK: %[[HI:.*]] = llvm.mlir.constant(dense<511> : vector<16xi32>)
// CHECK: %[[MN:.*]] = "xllvm.intr.aie2p.vmin.ge32"(%[[I1]], %[[HI]], %{{.*}})
// CHECK: %[[I2:.*]] = llvm.extractvalue %[[MN]][0]
// CHECK: %[[ABPTR:.*]] = llvm.extractvalue %[[AB]][1]
// CHECK: %[[ABOFF:.*]] = llvm.extractvalue %[[AB]][2]
// CHECK: %[[S32:.*]] = llvm.mlir.constant(128 : i64) : i64
// CHECK: %[[ABO:.*]] = llvm.add %[[ABOFF]], %[[S32]] : i64
// CHECK: %[[ABP:.*]] = llvm.getelementptr inbounds %[[ABPTR]][%[[ABO]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK: %[[ABI:.*]] = llvm.ptrtoint %[[ABP]] : !llvm.ptr to i32
// CHECK: %[[ABV:.*]] = vector.broadcast %[[ABI]] : i32 to vector<16xi32>
// CHECK: llvm.extractvalue %[[CD]][1]
// CHECK: %[[CDI:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr to i32
// CHECK: %[[CDV:.*]] = vector.broadcast %[[CDI]] : i32 to vector<16xi32>
// CHECK: %[[M:.*]] = llvm.mlir.constant(52428 : i32) : i32
// CHECK: %[[BASE:.*]] = "xllvm.intr.aie2p.vsel32"(%[[ABV]], %[[CDV]], %[[M]])
// CHECK: %[[ADDR:.*]] = llvm.add %[[BASE]], %[[I2]] : vector<16xi32>
// CHECK: %[[P0:.*]] = vector.shuffle %[[ADDR]], %[[ADDR]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK: %[[L0:.*]] = "xllvm.intr.aie2p.load.4x64.lo"(%[[P0]]) : (vector<8xi32>) -> vector<8xi32>
// CHECK: %[[H0:.*]] = "xllvm.intr.aie2p.load.4x64.hi"(%[[P0]]) : (vector<8xi32>) -> vector<8xi32>
// CHECK: %[[A:.*]] = vector.shuffle %[[L0]], %[[H0]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
// CHECK: %[[P1:.*]] = vector.shuffle %[[ADDR]], %[[ADDR]] [8, 9, 10, 11, 12, 13, 14, 15]
// CHECK: %[[L1:.*]] = "xllvm.intr.aie2p.load.4x64.lo"(%[[P1]])
// CHECK: %[[H1:.*]] = "xllvm.intr.aie2p.load.4x64.hi"(%[[P1]])
// CHECK: %[[B:.*]] = vector.shuffle %[[L1]], %[[H1]]
// CHECK: %[[M5:.*]] = llvm.mlir.constant(5 : i32) : i32
// CHECK: %[[OFFI:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[A]], %[[B]], %[[M5]])
// CHECK: %[[OFF:.*]] = vector.bitcast %[[OFFI]] : vector<16xi32> to vector<16xf32>
// CHECK: %[[M24:.*]] = llvm.mlir.constant(24 : i32) : i32
// CHECK: %[[SLI:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[A]], %[[B]], %[[M24]])
// CHECK: %[[SL:.*]] = vector.bitcast %[[SLI]] : vector<16xi32> to vector<32xbf16>
// CHECK: %[[Z:.*]] = llvm.mlir.constant(dense<0.000000e+00> : vector<16xbf16>)
// CHECK: %[[XW:.*]] = vector.shuffle %[[Z]], %[[X]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
// CHECK: %[[ACC:.*]] = vector.shuffle %[[OFF]], %[[OFF]]
// CHECK: %[[CONF:.*]] = llvm.mlir.constant(60 : i32) : i32
// CHECK: %[[MAC:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"(%[[SL]], %[[XW]], %[[ACC]], %[[CONF]])
// CHECK: %[[R:.*]] = vector.shuffle %[[MAC]], %[[MAC]] [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
// CHECK: return %[[R]] : vector<16xf32>
func.func @silu(%x: vector<16xbf16>, %ab: memref<256xf32>, %cd: memref<256xf32>) -> vector<16xf32> {
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32>, memref<256xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// A finer table: 256 segments of 2^-4 from segment 128, so the shift is 8 and
// the clamp spans 256 segments of 16 bytes around it.
// CHECK-LABEL: @fine
// CHECK: llvm.mlir.constant(8 : i32) : i32
// CHECK: "xllvm.intr.aie2p.v16bf16.to.v16i32"
// CHECK: llvm.mlir.constant(dense<-2048> : vector<16xi32>)
// CHECK: llvm.mlir.constant(dense<2047> : vector<16xi32>)
// CHECK: llvm.mlir.constant(512 : i64) : i64
func.func @fine(%x: vector<16xbf16>, %ab: memref<1024xf32>, %cd: memref<1024xf32>) -> vector<16xf32> {
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -4 : i32, bias = 128 : i32} : vector<16xbf16>, memref<1024xf32>, memref<1024xf32> -> vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// A view with a dynamic offset: segment `bias` is at the view's offset plus
// 4 * bias words.
// CHECK-LABEL: @offset_view
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[2]
// CHECK: %[[B:.*]] = llvm.mlir.constant(128 : i64) : i64
// CHECK: %[[O:.*]] = llvm.add %[[OFF]], %[[B]] : i64
// CHECK: llvm.getelementptr inbounds %{{.*}}[%[[O]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
func.func @offset_view(%x: vector<16xbf16>, %ab: memref<256xf32, strided<[1], offset: ?>>, %cd: memref<256xf32, strided<[1], offset: ?>>) -> vector<16xf32> {
  %0 = aievec.linear_approx %x, %ab, %cd {step_bits = -2 : i32, bias = 32 : i32} : vector<16xbf16>, memref<256xf32, strided<[1], offset: ?>>, memref<256xf32, strided<[1], offset: ?>> -> vector<16xf32>
  return %0 : vector<16xf32>
}
