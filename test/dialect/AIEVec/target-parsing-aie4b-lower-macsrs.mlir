//
// target-parsing-aie4b-lower-macsrs.mlir
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Fuse widened i16 products into MAC; shift/truncate stays arithmetic since
// the SRS rounding and saturation modes are mutable.
//
// RUN: aie-opt %s -split-input-file --lower-vector-to-aievec="aie-target=aie4b" | FileCheck %s --check-prefixes=CHECK,LOWER --implicit-check-not=aievec.aie4.srs_i32_i16
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4b" | FileCheck %s --check-prefixes=CHECK,CONVERT --implicit-check-not=aievec.aie4.srs_i32_i16

// CHECK-LABEL: func.func @mac_v32i16_acc_v32i32
// CHECK: aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2 : vector<32xi16>, vector<32xi32>
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.addi
// CHECK-NOT: arith.extsi
func.func @mac_v32i16_acc_v32i32(%a : vector<32xi16>, %b : vector<32xi16>,
                                 %acc : vector<32xi32>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %s = arith.addi %acc, %p : vector<32xi32>
  return %s : vector<32xi32>
}

// -----

// `arith.addi` is commutative, so the product may appear on either side.
// CHECK-LABEL: func.func @mac_operands_swapped
// CHECK: aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2 : vector<32xi16>, vector<32xi32>
func.func @mac_operands_swapped(%a : vector<32xi16>, %b : vector<32xi16>,
                                %acc : vector<32xi32>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %s = arith.addi %p, %acc : vector<32xi32>
  return %s : vector<32xi32>
}

// -----

// CHECK-LABEL: func.func @plain_addi_untouched
// CHECK: arith.addi
// CHECK-NOT: aievec.aie4.mac_ewise_i16_i32
func.func @plain_addi_untouched(%a : vector<32xi32>, %b : vector<32xi32>) -> vector<32xi32> {
  %0 = arith.addi %a, %b : vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// i32 operands without i16 sign extensions do not match the native MAC.
// CHECK-LABEL: func.func @mac_not_widened_from_i16
// CHECK: arith.muli
// CHECK: arith.addi
// CHECK-NOT: aievec.aie4.mac_ewise_i16_i32
func.func @mac_not_widened_from_i16(%a : vector<32xi32>, %b : vector<32xi32>,
                                    %acc : vector<32xi32>) -> vector<32xi32> {
  %p = arith.muli %a, %b : vector<32xi32>
  %s = arith.addi %acc, %p : vector<32xi32>
  return %s : vector<32xi32>
}

// -----

// The i16 MAC requires 32 lanes; leave 16-lane arithmetic unchanged.
// CHECK-LABEL: func.func @mac_v16_untouched
// CHECK: arith.muli
// CHECK-NOT: aievec.aie4.mac_ewise_i16_i32
func.func @mac_v16_untouched(%a : vector<16xi16>, %b : vector<16xi16>,
                             %acc : vector<16xi32>) -> vector<16xi32> {
  %ea = arith.extsi %a : vector<16xi16> to vector<16xi32>
  %eb = arith.extsi %b : vector<16xi16> to vector<16xi32>
  %p = arith.muli %ea, %eb : vector<16xi32>
  %s = arith.addi %acc, %p : vector<16xi32>
  return %s : vector<16xi32>
}

// -----

// Preserve floor rounding and wrapping without assuming the current SRS modes.
// CHECK-LABEL: func.func @srs_shift_narrow
// CHECK: arith.shrsi
// CHECK: arith.trunci
func.func @srs_shift_narrow(%acc : vector<32xi32>) -> vector<32xi16> {
  %sh = arith.constant dense<4> : vector<32xi32>
  %r = arith.shrsi %acc, %sh : vector<32xi32>
  %t = arith.trunci %r : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// A zero shift may fold away; narrowing must remain arithmetic.
// CHECK-LABEL: func.func @srs_shift_zero
// CHECK: arith.trunci
func.func @srs_shift_zero(%acc : vector<32xi32>) -> vector<32xi16> {
  %sh = arith.constant dense<0> : vector<32xi32>
  %r = arith.shrsi %acc, %sh : vector<32xi32>
  %t = arith.trunci %r : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// CHECK-LABEL: func.func @clamped_narrow_is_not_srs
// CHECK: arith.trunci
// CHECK-NOT: aievec.aie4.srs_i32_i16
func.func @clamped_narrow_is_not_srs(%acc : vector<32xi32>) -> vector<32xi16> {
  %sh = arith.constant dense<4> : vector<32xi32>
  %lo = arith.constant dense<-32768> : vector<32xi32>
  %hi = arith.constant dense<32767> : vector<32xi32>
  %r = arith.shrsi %acc, %sh : vector<32xi32>
  %m = arith.maxsi %r, %lo : vector<32xi32>
  %n = arith.minsi %m, %hi : vector<32xi32>
  %t = arith.trunci %n : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// CHECK-LABEL: func.func @srs_dynamic_shift_untouched
// CHECK: arith.trunci
// CHECK-NOT: aievec.aie4.srs_i32_i16
func.func @srs_dynamic_shift_untouched(%acc : vector<32xi32>,
                                       %sh : vector<32xi32>) -> vector<32xi16> {
  %r = arith.shrsi %acc, %sh : vector<32xi32>
  %t = arith.trunci %r : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// MAC fusion remains enabled while its shift/truncate consumers stay generic.
// CHECK-LABEL: func.func @mac_then_srs
// CHECK: %[[M:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2
// CHECK: arith.shrsi %[[M]]
// CHECK: arith.trunci
func.func @mac_then_srs(%a : vector<32xi16>, %b : vector<32xi16>,
                        %acc : vector<32xi32>) -> vector<32xi16> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %s = arith.addi %acc, %p : vector<32xi32>
  %sh = arith.constant dense<6> : vector<32xi32>
  %r = arith.shrsi %s, %sh : vector<32xi32>
  %t = arith.trunci %r : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// AIE4 UPS

// CHECK-LABEL: func.func @ups_signed_widen
// CHECK: aievec.aie4.ups_i16_i32 %arg0 {shift = 0 : i32} : vector<32xi16>, vector<32xi32>
// CHECK-NOT: arith.extsi
func.func @ups_signed_widen(%a : vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extsi %a : vector<32xi16> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// CHECK-LABEL: func.func @ups_unsigned_widen
// CHECK: aievec.aie4.ups_i16_i32 %arg0 {isSigned = false, shift = 0 : i32} : vector<32xi16>, vector<32xi32>
// CHECK-NOT: arith.extui
func.func @ups_unsigned_widen(%a : vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extui %a : vector<32xi16> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// No 16-lane UPS intrinsic.
// CHECK-LABEL: func.func @ups_wrong_shape_untouched
// CHECK: arith.extsi
// CHECK-NOT: aievec.aie4.ups_i16_i32
func.func @ups_wrong_shape_untouched(%a : vector<16xi16>) -> vector<16xi32> {
  %0 = arith.extsi %a : vector<16xi16> to vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// MAC fusion absorbs its input extensions before standalone UPS lowering.
// CHECK-LABEL: func.func @mac_extsi_not_stolen_by_ups
// CHECK-NOT: aievec.aie4.ups_i16_i32
// CHECK: aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2 : vector<32xi16>, vector<32xi32>
// CHECK-NOT: aievec.aie4.ups_i16_i32
func.func @mac_extsi_not_stolen_by_ups(%a : vector<32xi16>, %b : vector<32xi16>,
                                       %acc : vector<32xi32>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %s = arith.addi %acc, %p : vector<32xi32>
  return %s : vector<32xi32>
}

// -----

// Lowering retains UPS and truncation; the full pipeline folds the identity.
// CHECK-LABEL: func.func @ups_trunc_roundtrip
// LOWER: %[[U:.*]] = aievec.aie4.ups_i16_i32 %arg0 {shift = 0 : i32} : vector<32xi16>, vector<32xi32>
// LOWER: %[[R:.*]] = arith.trunci %[[U]] : vector<32xi32> to vector<32xi16>
// LOWER: return %[[R]] : vector<32xi16>
// CONVERT-NEXT: return %arg0 : vector<32xi16>
func.func @ups_trunc_roundtrip(%a : vector<32xi16>) -> vector<32xi16> {
  %0 = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %sh = arith.constant dense<0> : vector<32xi32>
  %r = arith.shrsi %0, %sh : vector<32xi32>
  %t = arith.trunci %r : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// AIE4 bf16 widening and generic narrowing

// bf16 -> f32 widening is exact, so it does not depend on conversion modes.
// CHECK-LABEL: func.func @conv_bf16_to_f32
// CHECK: aievec.aie4.conv_bf16_f32 %arg0 : vector<32xbf16>, vector<32xf32>
// CHECK-NOT: arith.extf
func.func @conv_bf16_to_f32(%a : vector<32xbf16>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// Preserve arithmetic narrowing independently of ambient conversion modes.
// CHECK-LABEL: func.func @conv_f32_to_bf16
// CHECK: arith.truncf %arg0 : vector<32xf32> to vector<32xbf16>
// CHECK-NOT: aievec.aie4.conv_f32_bf16
func.func @conv_f32_to_bf16(%a : vector<32xf32>) -> vector<32xbf16> {
  %0 = arith.truncf %a : vector<32xf32> to vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// No 16-lane conv intrinsic: computed on 32 lanes.
// CHECK-LABEL: func.func @conv_16_lanes
// CHECK: %[[W:.*]] = aievec.aie4.conv_bf16_f32 %{{.*}} : vector<32xbf16>, vector<32xf32>
// CHECK: vector.extract_strided_slice %[[W]] offsets = [0], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
// CHECK-NOT: arith.extf
func.func @conv_16_lanes(%a : vector<16xbf16>) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// CHECK-LABEL: func.func @conv_wrong_type_untouched
// CHECK: arith.extf
// CHECK-NOT: aievec.aie4.conv_bf16_f32
func.func @conv_wrong_type_untouched(%a : vector<32xf16>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xf16> to vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @bf16_add_via_f32_conv
// CHECK: %[[A:.*]] = aievec.aie4.conv_bf16_f32 %arg0 : vector<32xbf16>, vector<32xf32>
// CHECK: %[[B:.*]] = aievec.aie4.conv_bf16_f32 %arg1 : vector<32xbf16>, vector<32xf32>
// CHECK: %[[S:.*]] = arith.addf %[[A]], %[[B]] : vector<32xf32>
// CHECK: arith.truncf %[[S]] : vector<32xf32> to vector<32xbf16>
// CHECK-NOT: arith.extf
func.func @bf16_add_via_f32_conv(%a : vector<32xbf16>, %b : vector<32xbf16>)
    -> vector<32xbf16> {
  %ea = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %eb = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %s = arith.addf %ea, %eb : vector<32xf32>
  %r = arith.truncf %s : vector<32xf32> to vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: func.func @bf16_sub_via_f32_conv
// CHECK: %[[A:.*]] = aievec.aie4.conv_bf16_f32 %arg0 : vector<32xbf16>, vector<32xf32>
// CHECK: %[[B:.*]] = aievec.aie4.conv_bf16_f32 %arg1 : vector<32xbf16>, vector<32xf32>
// CHECK: %[[S:.*]] = arith.subf %[[A]], %[[B]] : vector<32xf32>
// CHECK: arith.truncf %[[S]] : vector<32xf32> to vector<32xbf16>
func.func @bf16_sub_via_f32_conv(%a : vector<32xbf16>, %b : vector<32xbf16>)
    -> vector<32xbf16> {
  %ea = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %eb = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %s = arith.subf %ea, %eb : vector<32xf32>
  %r = arith.truncf %s : vector<32xf32> to vector<32xbf16>
  return %r : vector<32xbf16>
}
