//
// aie4-float-subnormal-permission.mlir
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The native AIE4 f32 multiply, MAC and MSC treat subnormal inputs as zero
// and return zero for subnormal results. For example, 2^-127 * 2 gives 0
// instead of 2^-126, 2^-126 * 0.5 gives 0 instead of 2^-127, and
// 2^-126 + 1 * 2^-127 gives 2^-126 instead of 1.5 * 2^-126. Neither IEEE
// arith nor `contract` allows that, so the lowering needs
// aie4-flush-subnormals in addition to `contract` for fusion, and leaves ops
// with an explicit rounding mode alone.
//
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4b" | FileCheck %s --check-prefixes=CHECK,STRICT
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4b aie4-flush-subnormals" | FileCheck %s --check-prefixes=CHECK,FLUSH
// RUN: aie-opt %s -split-input-file --lower-vector-to-aievec="aie-target=aie4b aie4-flush-subnormals" | FileCheck %s --check-prefixes=CHECK,FLUSH

// CHECK-LABEL: func.func @mulf
// STRICT: arith.mulf %arg0, %arg1 : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: aievec.aie4.mul_ewise_f32 %arg0, %arg1 : vector<32xf32>
// FLUSH-NOT: arith.mulf
func.func @mulf(%a : vector<32xf32>, %b : vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// `contract` alone allows fusion but not flushing.
// CHECK-LABEL: func.func @mac_contract
// STRICT: %[[M:.*]] = arith.mulf %arg0, %arg1 fastmath<contract> : vector<32xf32>
// STRICT: arith.addf %arg2, %[[M]] fastmath<contract> : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: aievec.aie4.mac_ewise_f32 %arg0, %arg1, %arg2 : vector<32xf32>
// FLUSH-NOT: arith.mulf
// FLUSH-NOT: arith.addf
func.func @mac_contract(%a : vector<32xf32>, %b : vector<32xf32>,
                        %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b fastmath<contract> : vector<32xf32>
  %s = arith.addf %acc, %m fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// Flushing alone allows the native multiply but not fusion.
// CHECK-LABEL: func.func @mac_no_contract
// STRICT: %[[M:.*]] = arith.mulf %arg0, %arg1 : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: %[[M:.*]] = aievec.aie4.mul_ewise_f32 %arg0, %arg1 : vector<32xf32>
// CHECK: arith.addf %arg2, %[[M]] : vector<32xf32>
// CHECK-NOT: aievec.aie4.mac_ewise_f32
func.func @mac_no_contract(%a : vector<32xf32>, %b : vector<32xf32>,
                           %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b : vector<32xf32>
  %s = arith.addf %acc, %m : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @msc_contract
// STRICT: %[[M:.*]] = arith.mulf %arg0, %arg1 fastmath<contract> : vector<32xf32>
// STRICT: arith.subf %arg2, %[[M]] fastmath<contract> : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: aievec.aie4.msc_ewise_f32 %arg0, %arg1, %arg2 : vector<32xf32>
// FLUSH-NOT: arith.mulf
// FLUSH-NOT: arith.subf
func.func @msc_contract(%a : vector<32xf32>, %b : vector<32xf32>,
                        %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b fastmath<contract> : vector<32xf32>
  %s = arith.subf %acc, %m fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// bf16 subnormals flush too. The exact widening still lowers natively.
// An fma rounds once, so it needs no contract.
// CHECK-LABEL: func.func @fma
// STRICT: vector.fma %arg0, %arg1, %arg2 : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: aievec.aie4.mac_ewise_f32 %arg0, %arg1, %arg2 : vector<32xf32>
// FLUSH-NOT: vector.fma
func.func @fma(%a : vector<32xf32>, %b : vector<32xf32>, %c : vector<32xf32>) -> vector<32xf32> {
  %0 = vector.fma %a, %b, %c : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @fma_bf16_factors
// STRICT: vector.fma %{{.*}}, %{{.*}}, %arg2 : vector<32xf32>
// STRICT-NOT: aievec.aie4
// FLUSH: aievec.aie4.mac_ewise_bf16_f32 %arg0, %arg1, %arg2 : vector<32xbf16>, vector<32xf32>
// FLUSH-NOT: vector.fma
func.func @fma_bf16_factors(%a : vector<32xbf16>, %b : vector<32xbf16>, %c : vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = vector.fma %0, %1, %c : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

// One factor from bf16 is not enough for the bf16 MAC.
// CHECK-LABEL: func.func @fma_one_bf16_factor
// FLUSH: %[[A:.*]] = aievec.aie4.conv_bf16_f32 %arg0
// FLUSH: aievec.aie4.mac_ewise_f32 %[[A]], %arg1, %arg2 : vector<32xf32>
func.func @fma_one_bf16_factor(%a : vector<32xbf16>, %b : vector<32xf32>, %c : vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = vector.fma %0, %b, %c : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @fma_16
// FLUSH: %[[R:.*]] = aievec.aie4.mac_ewise_f32 %{{.*}}, %{{.*}}, %{{.*}} : vector<32xf32>
// FLUSH: vector.extract_strided_slice %[[R]] offsets = [0], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
func.func @fma_16(%a : vector<16xf32>, %b : vector<16xf32>, %c : vector<16xf32>) -> vector<16xf32> {
  %0 = vector.fma %a, %b, %c : vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// CHECK-LABEL: func.func @bf16_mul
// STRICT-DAG: %[[A:.*]] = aievec.aie4.conv_bf16_f32 %arg0
// STRICT-DAG: %[[B:.*]] = aievec.aie4.conv_bf16_f32 %arg1
// STRICT: arith.mulf %[[A]], %[[B]] : vector<32xf32>
// FLUSH: aievec.aie4.mul_ewise_bf16_f32 %arg0, %arg1 : vector<32xbf16>, vector<32xf32>
// FLUSH-NOT: arith.mulf
func.func @bf16_mul(%a : vector<32xbf16>, %b : vector<32xbf16>)
    -> vector<32xf32> {
  %ea = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %eb = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %m = arith.mulf %ea, %eb : vector<32xf32>
  return %m : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @bf16_mac_contract
// STRICT: arith.mulf
// STRICT: arith.addf
// STRICT-NOT: aievec.aie4.mac_ewise_bf16_f32
// FLUSH: aievec.aie4.mac_ewise_bf16_f32 %arg0, %arg1, %arg2 : vector<32xbf16>, vector<32xf32>
func.func @bf16_mac_contract(%a : vector<32xbf16>, %b : vector<32xbf16>,
                             %acc : vector<32xf32>) -> vector<32xf32> {
  %ea = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %eb = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %m = arith.mulf %ea, %eb fastmath<contract> : vector<32xf32>
  %s = arith.addf %acc, %m fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// crVecRnd may differ from nearest-even even when flushing is permitted.
// CHECK-LABEL: func.func @mac_nearest_even
// CHECK: arith.mulf %arg0, %arg1 to_nearest_even
// CHECK: arith.addf %arg2, %{{.*}} to_nearest_even
// CHECK-NOT: aievec.aie4.mac_ewise_f32
func.func @mac_nearest_even(%a : vector<32xf32>, %b : vector<32xf32>,
                            %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b to_nearest_even fastmath<contract> : vector<32xf32>
  %s = arith.addf %acc, %m to_nearest_even fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// Any other rounding mode keeps the op generic, even with flushing allowed.
// CHECK-LABEL: func.func @mulf_downward
// CHECK: arith.mulf %arg0, %arg1 downward : vector<32xf32>
// CHECK-NOT: aievec.aie4
func.func @mulf_downward(%a : vector<32xf32>, %b : vector<32xf32>)
    -> vector<32xf32> {
  %0 = arith.mulf %a, %b downward : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// A directed rounding on the add blocks fusion; the multiply still lowers.
// CHECK-LABEL: func.func @mac_add_toward_zero
// STRICT: %[[M:.*]] = arith.mulf %arg0, %arg1 fastmath<contract> : vector<32xf32>
// FLUSH: %[[M:.*]] = aievec.aie4.mul_ewise_f32 %arg0, %arg1 : vector<32xf32>
// CHECK: arith.addf %arg2, %[[M]] toward_zero fastmath<contract> : vector<32xf32>
// CHECK-NOT: aievec.aie4.mac_ewise_f32
func.func @mac_add_toward_zero(%a : vector<32xf32>, %b : vector<32xf32>,
                               %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b fastmath<contract> : vector<32xf32>
  %s = arith.addf %acc, %m toward_zero fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}

// -----

// A directed rounding on the multiply blocks fusion and the native multiply.
// CHECK-LABEL: func.func @msc_mul_upward
// CHECK: %[[M:.*]] = arith.mulf %arg0, %arg1 upward fastmath<contract> : vector<32xf32>
// CHECK: arith.subf %arg2, %[[M]] fastmath<contract> : vector<32xf32>
// CHECK-NOT: aievec.aie4
func.func @msc_mul_upward(%a : vector<32xf32>, %b : vector<32xf32>,
                          %acc : vector<32xf32>) -> vector<32xf32> {
  %m = arith.mulf %a, %b upward fastmath<contract> : vector<32xf32>
  %s = arith.subf %acc, %m fastmath<contract> : vector<32xf32>
  return %s : vector<32xf32>
}
