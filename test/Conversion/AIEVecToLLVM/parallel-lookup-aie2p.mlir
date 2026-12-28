//===- parallel-lookup-aie2p.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// 256 entries, the integer part of x at 8 fixed-point bits. The index is the
// low 16 bits of x * 2^8 masked to the eight bits that make it, then shifted
// right by 8 - 2 into a byte offset (four bytes an entry): with only those
// bits left the shift is exact in any rounding mode. Lanes address the two
// tables in alternating pairs; two 8-lane lookups, then their 16-bit values.
// CHECK-LABEL: @exp_int
// CHECK-SAME: %[[X:[^:]*]]: vector<16xbf16>, %[[ABM:[^:]*]]: memref<512xbf16>, %[[CDM:[^:]*]]: memref<512xbf16>
// CHECK-DAG: %[[AB:.*]] = builtin.unrealized_conversion_cast %[[ABM]] : memref<512xbf16> to !llvm.struct
// CHECK-DAG: %[[CD:.*]] = builtin.unrealized_conversion_cast %[[CDM]] : memref<512xbf16> to !llvm.struct
// CHECK: %[[FB:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK: %[[I0:.*]] = "xllvm.intr.aie2p.v16bf16.to.v16i32"(%[[X]], %[[FB]])
// CHECK: %[[M2:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: %[[SH:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[I0]], %[[I0]], %[[M2]])
// CHECK: %[[LO8:.*]] = vector.shuffle %[[SH]], %[[SH]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK: %[[LOW:.*]] = vector.bitcast %[[LO8]] : vector<8xi32> to vector<16xi16>
// CHECK: %[[BITS:.*]] = llvm.mlir.constant(dense<-256> : vector<16xi16>)
// CHECK: %[[IDX:.*]] = llvm.and %[[LOW]], %[[BITS]] : vector<16xi16>
// CHECK: %[[UPS:.*]] = "xllvm.intr.aie2p.acc64.v16.I256.ups"(%[[IDX]], %{{.*}}, %{{.*}})
// CHECK: %[[S6:.*]] = llvm.mlir.constant(6 : i32) : i32
// CHECK: %[[I4:.*]] = "xllvm.intr.aie2p.I512.v16.acc64.srs"(%[[UPS]], %[[S6]], %{{.*}})
// CHECK: %[[ABPTR:.*]] = llvm.extractvalue %[[AB]][1]
// CHECK: %[[ABOFF:.*]] = llvm.extractvalue %[[AB]][2]
// CHECK: %[[ABP:.*]] = llvm.getelementptr inbounds %[[ABPTR]][%[[ABOFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, bf16
// CHECK: %[[ABI:.*]] = llvm.ptrtoint %[[ABP]] : !llvm.ptr to i32
// CHECK: %[[ABV:.*]] = vector.broadcast %[[ABI]] : i32 to vector<16xi32>
// CHECK: llvm.extractvalue %[[CD]][1]
// CHECK: %[[CDI:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr to i32
// CHECK: %[[CDV:.*]] = vector.broadcast %[[CDI]] : i32 to vector<16xi32>
// CHECK: %[[M:.*]] = llvm.mlir.constant(52428 : i32) : i32
// CHECK: %[[BASE:.*]] = "xllvm.intr.aie2p.vsel32"(%[[ABV]], %[[CDV]], %[[M]])
// CHECK: %[[ADDR:.*]] = llvm.add %[[BASE]], %[[I4]] : vector<16xi32>
// CHECK: %[[P0:.*]] = vector.shuffle %[[ADDR]], %[[ADDR]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK: %[[L0:.*]] = "xllvm.intr.aie2p.load.4x16.lo"(%[[P0]]) : (vector<8xi32>) -> vector<8xi32>
// CHECK: %[[H0:.*]] = "xllvm.intr.aie2p.load.4x16.hi"(%[[P0]]) : (vector<8xi32>) -> vector<8xi32>
// CHECK: %[[A:.*]] = vector.shuffle %[[L0]], %[[H0]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
// CHECK: %[[P1:.*]] = vector.shuffle %[[ADDR]], %[[ADDR]] [8, 9, 10, 11, 12, 13, 14, 15]
// CHECK: %[[L1:.*]] = "xllvm.intr.aie2p.load.4x16.lo"(%[[P1]])
// CHECK: %[[H1:.*]] = "xllvm.intr.aie2p.load.4x16.hi"(%[[P1]])
// CHECK: %[[B:.*]] = vector.shuffle %[[L1]], %[[H1]]
// CHECK: %[[M24:.*]] = llvm.mlir.constant(24 : i32) : i32
// CHECK: %[[V:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[A]], %[[B]], %[[M24]])
// CHECK: %[[V8:.*]] = vector.shuffle %[[V]], %[[V]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK: %[[R:.*]] = vector.bitcast %[[V8]] : vector<8xi32> to vector<16xbf16>
// CHECK: return %[[R]] : vector<16xbf16>
func.func @exp_int(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 8 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// The fractional part: 256 entries at step 0, the low eight bits shifted left
// by 2.
// CHECK-LABEL: @exp_frac
// CHECK: %[[BITS:.*]] = llvm.mlir.constant(dense<255> : vector<16xi16>)
// CHECK: llvm.and %{{.*}}, %[[BITS]] : vector<16xi16>
// CHECK: %[[UPS:.*]] = "xllvm.intr.aie2p.acc64.v16.I256.ups"
// CHECK: %[[SM2:.*]] = llvm.mlir.constant(-2 : i32) : i32
// CHECK: "xllvm.intr.aie2p.I512.v16.acc64.srs"(%[[UPS]], %[[SM2]], %{{.*}})
func.func @exp_frac(%x: vector<16xbf16>, %ab: memref<512xbf16>, %cd: memref<512xbf16>) -> vector<16xbf16> {
  %0 = aievec.parallel_lookup %x, %ab, %cd {fixed_bits = 8 : i32, step_bits = 0 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// An i16 source is the index itself: 4096 entries at step 0, its low twelve
// bits shifted left by 2; no conversion from bf16.
// CHECK-LABEL: @by_index
// CHECK-SAME: %[[I:[^:]*]]: vector<16xi16>
// CHECK-NOT: v16bf16.to.v16i32
// CHECK: %[[BITS:.*]] = llvm.mlir.constant(dense<4095> : vector<16xi16>)
// CHECK: %[[IDX:.*]] = llvm.and %[[I]], %[[BITS]] : vector<16xi16>
// CHECK: %[[UPS:.*]] = "xllvm.intr.aie2p.acc64.v16.I256.ups"(%[[IDX]], %{{.*}}, %{{.*}})
// CHECK: %[[SM2:.*]] = llvm.mlir.constant(-2 : i32) : i32
// CHECK: "xllvm.intr.aie2p.I512.v16.acc64.srs"(%[[UPS]], %[[SM2]], %{{.*}})
// CHECK: "xllvm.intr.aie2p.load.4x16.lo"
func.func @by_index(%i: vector<16xi16>, %ab: memref<8192xbf16>, %cd: memref<8192xbf16>) -> vector<16xbf16> {
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi16>, memref<8192xbf16>, memref<8192xbf16> -> vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// An i8 source indexes a table of i32 entries, as aie::parallel_lookup<uint8,
// aie::lut<4, uint32>> does: the bytes unpacked unsigned to 16 bits, no mask
// (256 entries take every byte), shifted left by 3 (eight bytes an entry and
// its copy), two 8-lane 32-bit lookups and their 16 entries.
// CHECK-LABEL: @by_byte
// CHECK-SAME: %[[I:[^:]*]]: vector<16xi8>, %[[ABM:[^:]*]]: memref<512xi32>
// CHECK: %[[B:.*]] = vector.shuffle %[[I]], %[[I]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
// CHECK: %[[Z:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[U:.*]] = "xllvm.intr.aie2p.unpack.I512.I16.I8"(%[[B]], %[[Z]]) : (vector<32xi8>, i32) -> vector<32xi16>
// CHECK-NOT: llvm.and
// CHECK: "xllvm.intr.aie2p.acc64.v16.I256.ups"
// CHECK: %[[SM3:.*]] = llvm.mlir.constant(-3 : i32) : i32
// CHECK: "xllvm.intr.aie2p.I512.v16.acc64.srs"(%{{.*}}, %[[SM3]], %{{.*}})
// CHECK: llvm.getelementptr inbounds %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// CHECK: "xllvm.intr.aie2p.vsel32"
// CHECK: "xllvm.intr.aie2p.load.4x32.lo"
// CHECK: "xllvm.intr.aie2p.load.4x32.hi"
// CHECK: "xllvm.intr.aie2p.load.4x32.lo"
// CHECK: "xllvm.intr.aie2p.load.4x32.hi"
// CHECK: %[[M4:.*]] = llvm.mlir.constant(4 : i32) : i32
// CHECK: %[[R:.*]] = "xllvm.intr.aie2p.vshuffle"(%{{.*}}, %{{.*}}, %[[M4]])
// CHECK: return %[[R]] : vector<16xi32>
func.func @by_byte(%i: vector<16xi8>, %ab: memref<512xi32>, %cd: memref<512xi32>) -> vector<16xi32> {
  %0 = aievec.parallel_lookup %i, %ab, %cd {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xi8>, memref<512xi32>, memref<512xi32> -> vector<16xi32>
  return %0 : vector<16xi32>
}
