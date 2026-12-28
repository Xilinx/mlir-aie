//===- bank_pinned_global.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=2 tilerow=2" %s | FileCheck %s
// RUN: aie-opt --aie-standard-lowering="tilecol=2 tilerow=2" %s | aie-opt --convert-aievec-to-llvm="aie-target=aie2p" --finalize-memref-to-llvm --convert-func-to-llvm="use-bare-ptr-memref-call-conv" --convert-to-llvm --reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

// A constant memref.global with aie.mem_bank becomes an LLVM global in that
// bank's section, read through its address, in the core and in a function the
// core calls; one without stays a memref.global.
// CHECK-DAG: llvm.mlir.global private constant @tab(dense<1.000000e+00> : tensor<512xbf16>) {addr_space = 0 : i32, section = ".aie.bank1"} : !llvm.array<512 x bf16>
// CHECK-DAG: memref.global "private" constant @plain : memref<16xi32> = dense<1>
// A public one keeps external linkage, for a kernel object that names it.
// CHECK-DAG: llvm.mlir.global external constant @pub(dense<2> : tensor<16xi32>) {addr_space = 0 : i32, section = ".aie.bank3"} : !llvm.array<16 x i32>
// CHECK-LABEL: func.func private @unit
// CHECK: %[[A:.*]] = llvm.mlir.addressof @tab : !llvm.ptr
// CHECK: %[[D:.*]] = llvm.insertvalue %{{.*}}[4, 0]
// CHECK: %[[M:.*]] = builtin.unrealized_conversion_cast %[[D]] : !llvm.struct<(ptr, ptr, i32, array<1 x i32>, array<1 x i32>)> to memref<512xbf16>
// CHECK: aievec.parallel_lookup %{{.*}}, %[[M]], %[[M]]
// CHECK-LABEL: func.func @core_2_2
// CHECK: llvm.mlir.addressof @tab
// CHECK: memref.get_global @plain
// LLVM-NOT: unrealized_conversion_cast
// LLVM: llvm.mlir.global private constant @tab{{.*}}section = ".aie.bank1"
module {
  aie.device(npu2) {
    memref.global "private" constant @tab : memref<512xbf16> = dense<1.0> {aie.mem_bank = 1 : i32}
    memref.global "private" constant @plain : memref<16xi32> = dense<1>
    memref.global constant @pub : memref<16xi32> = dense<2> {aie.mem_bank = 3 : i32}
    func.func private @unit(%o: memref<16xbf16>, %i: index) {
      %g = memref.get_global @tab : memref<512xbf16>
      %x = arith.constant dense<3.0> : vector<16xbf16>
      %r = aievec.parallel_lookup %x, %g, %g {fixed_bits = 0 : i32, step_bits = 0 : i32} : vector<16xbf16>, memref<512xbf16>, memref<512xbf16> -> vector<16xbf16>
      vector.store %r, %o[%i] : memref<16xbf16>, vector<16xbf16>
      return
    }
    %t = aie.tile(2, 2)
    %b = aie.buffer(%t) {sym_name = "obuf"} : memref<16xbf16>
    %b2 = aie.buffer(%t) {sym_name = "obuf2"} : memref<16xi32>
    %c = aie.core(%t) {
      %z = arith.constant 0 : index
      func.call @unit(%b, %z) : (memref<16xbf16>, index) -> ()
      %g = memref.get_global @tab : memref<512xbf16>
      %v = vector.load %g[%z] : memref<512xbf16>, vector<16xbf16>
      vector.store %v, %b[%z] : memref<16xbf16>, vector<16xbf16>
      %p = memref.get_global @plain : memref<16xi32>
      %w = vector.load %p[%z] : memref<16xi32>, vector<16xi32>
      %q = memref.get_global @pub : memref<16xi32>
      %u = vector.load %q[%z] : memref<16xi32>, vector<16xi32>
      %wu = arith.addi %w, %u : vector<16xi32>
      vector.store %wu, %b2[%z] : memref<16xi32>, vector<16xi32>
      aie.end
    }
  } {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
}
