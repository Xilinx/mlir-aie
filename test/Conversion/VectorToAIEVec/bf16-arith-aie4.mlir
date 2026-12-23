// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" -split-input-file | FileCheck %s --check-prefix=STRICT

// bf16 add and subtract run in f32: native widening, f32 op, generic truncf.
// bf16 multiply runs as the native bf16 multiply into f32 and a truncf; without
// aie4-flush-subnormals the f32 multiply stays generic.
// fma is computed in f32 and rounded once; it uses the native multiply, so
// it needs aie4-flush-subnormals.

// STRICT-LABEL: @mulf_bf16_32
// STRICT: arith.mulf %{{.*}}, %{{.*}} : vector<32xf32>
// STRICT-NOT: aievec.aie4.mul_ewise_bf16_f32

// STRICT-LABEL: @fma_bf16_32
// STRICT: vector.fma %{{.*}} : vector<32xbf16>
// STRICT-NOT: aievec.aie4.mul_ewise_bf16_f32

// CHECK-LABEL: @addf_bf16_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// CHECK: %[[WA:.*]] = aievec.aie4.conv_bf16_f32 %[[A]]
// CHECK: %[[WB:.*]] = aievec.aie4.conv_bf16_f32 %[[B]]
// CHECK: %[[S:.*]] = arith.addf %[[WA]], %[[WB]] : vector<32xf32>
// CHECK: %[[R:.*]] = arith.truncf %[[S]] : vector<32xf32> to vector<32xbf16>
// CHECK: return %[[R]]
func.func @addf_bf16_32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.addf %a, %b : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: @mulf_bf16_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// CHECK: %[[P:.*]] = aievec.aie4.mul_ewise_bf16_f32 %[[A]], %[[B]] : vector<32xbf16>, vector<32xf32>
// CHECK: %[[R:.*]] = arith.truncf %[[P]] : vector<32xf32> to vector<32xbf16>
// CHECK: return %[[R]]
func.func @mulf_bf16_32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.mulf %a, %b : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: @subf_bf16_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// CHECK: %[[WA:.*]] = aievec.aie4.conv_bf16_f32 %[[A]]
// CHECK: %[[WB:.*]] = aievec.aie4.conv_bf16_f32 %[[B]]
// CHECK: %[[D:.*]] = arith.subf %[[WA]], %[[WB]] : vector<32xf32>
// CHECK: arith.truncf %[[D]] : vector<32xf32> to vector<32xbf16>
func.func @subf_bf16_32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.subf %a, %b : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// The f32 operation and the narrowing round to nearest even, so another
// rounding mode stays generic: upward, 1 + 2^-8 is 1.0078125 in bf16, not 1.
// CHECK-LABEL: @addf_bf16_upward
// CHECK: arith.addf %{{.*}}, %{{.*}} upward : vector<32xbf16>
// CHECK-NOT: aievec.aie4.conv_bf16_f32
func.func @addf_bf16_upward(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.addf %a, %b upward : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: @subf_bf16_toward_zero
// CHECK: arith.subf %{{.*}}, %{{.*}} toward_zero : vector<32xbf16>
// CHECK-NOT: aievec.aie4.conv_bf16_f32
func.func @subf_bf16_toward_zero(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.subf %a, %b toward_zero : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: @addf_bf16_nearest_even
// CHECK: arith.addf %{{.*}}, %{{.*}} to_nearest_even : vector<32xbf16>
func.func @addf_bf16_nearest_even(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.addf %a, %b to_nearest_even : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// Fastmath flags carry over to the f32 operation.
// CHECK-LABEL: @addf_bf16_fastmath
// CHECK: arith.addf {{.*}} fastmath<fast> : vector<32xf32>
func.func @addf_bf16_fastmath(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = arith.addf %a, %b fastmath<fast> : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// A chain narrows at every step, as bf16 arithmetic would.
// CHECK-LABEL: @chain
// CHECK-COUNT-2: arith.truncf
// CHECK-NOT: arith.addf {{.*}} : vector<32xbf16>
// CHECK-NOT: arith.subf {{.*}} : vector<32xbf16>
func.func @chain(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xbf16>) -> vector<32xbf16> {
  %s = arith.addf %a, %b : vector<32xbf16>
  %d = arith.subf %s, %c : vector<32xbf16>
  return %d : vector<32xbf16>
}

// -----

// fma rounds once: the f32 sum is rounded to odd using TwoSum's exact
// error, then narrowed. If any lane's f32 product overflows, an scf.if
// recomputes the vector at half scale (a's exponent decremented, c halved),
// doubles it, and selects it into those lanes; a non-finite c is returned as
// is. Finiteness tests shift the sign out rather than masking it, so they do
// not become a vector fabs, and every mask is a native compare.
// CHECK-LABEL: @fma_bf16_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>, %[[C:.*]]: vector<32xbf16>)
// CHECK-DAG: %[[TWO:.*]] = arith.constant dense<2.000000e+00> : vector<32xf32>
// CHECK-DAG: %[[HALF:.*]] = arith.constant dense<5.000000e-01> : vector<32xf32>
// CHECK-DAG: %[[EXP1:.*]] = arith.constant dense<128> : vector<32xi16>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[INF2:.*]] = arith.constant dense<-16777216> : vector<32xi32>
// CHECK-DAG: %[[VZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1> : vector<32xi32>
// CHECK-DAG: %[[VTWO:.*]] = arith.constant dense<2> : vector<32xi32>
// CHECK-DAG: %[[FIN2:.*]] = arith.constant dense<-16777219> : vector<32xi32>
// CHECK: %[[WA:.*]] = aievec.aie4.conv_bf16_f32 %[[A]]
// CHECK: %[[WB:.*]] = aievec.aie4.conv_bf16_f32 %[[B]]
// CHECK: %[[WC:.*]] = aievec.aie4.conv_bf16_f32 %[[C]]
// CHECK: %[[P:.*]] = aievec.aie4.mul_ewise_bf16_f32 %[[A]], %[[B]]
// CHECK: %[[S:.*]] = arith.addf %[[P]], %[[WC]] : vector<32xf32>
// CHECK: %[[BV:.*]] = arith.subf %[[S]], %[[P]]
// CHECK: %[[AV:.*]] = arith.subf %[[S]], %[[BV]]
// CHECK: %[[BR:.*]] = arith.subf %[[WC]], %[[BV]]
// CHECK: %[[AR:.*]] = arith.subf %[[P]], %[[AV]]
// CHECK: %[[E:.*]] = arith.addf %[[AR]], %[[BR]]
// CHECK: %[[SB:.*]] = arith.bitcast %[[S]] : vector<32xf32> to vector<32xi32>
// CHECK: %[[EB:.*]] = arith.bitcast %[[E]] : vector<32xf32> to vector<32xi32>
// CHECK: %[[E2:.*]] = arith.shli %[[EB]], %[[ONE]]
// CHECK: %[[E2M:.*]] = arith.subi %[[E2]], %[[VTWO]]
// CHECK: %[[INEXACT:.*]] = aievec.aie4.cmp %[[E2M]], %[[FIN2]][pred = <lt>, signed = false]
// CHECK: arith.xori %[[SB]], %[[EB]]
// CHECK: %[[DOWN:.*]] = arith.subi %[[SB]], %{{.*}}
// CHECK: %[[ODD:.*]] = arith.ori %[[DOWN]], %[[ONE]]
// CHECK: %[[RB:.*]] = aievec.aie4.sel %[[SB]], %[[ODD]], %[[INEXACT]]
// CHECK: %[[PB:.*]] = arith.bitcast %[[P]] : vector<32xf32> to vector<32xi32>
// CHECK: %[[P2:.*]] = arith.shli %[[PB]], %[[ONE]]
// CHECK: %[[PFIN:.*]] = aievec.aie4.cmp %[[P2]], %[[INF2]][pred = <lt>, signed = false]
// CHECK: %[[LANES:.*]] = aievec.aie4.sel %[[ONE]], %[[VZERO]], %[[PFIN]]
// CHECK: %[[ANY:.*]] = aievec.aie4.reduce <max> %[[LANES]] : vector<32xi32> -> i32
// CHECK: %[[COND:.*]] = arith.cmpi ne, %[[ANY]], %[[ZERO]] : i32
// CHECK: %[[RES:.*]] = scf.if %[[COND]] -> (vector<32xi32>) {
// CHECK:   %[[AI:.*]] = arith.bitcast %[[A]] : vector<32xbf16> to vector<32xi16>
// CHECK:   %[[AHI:.*]] = arith.subi %[[AI]], %[[EXP1]] : vector<32xi16>
// CHECK:   %[[AH:.*]] = arith.bitcast %[[AHI]] : vector<32xi16> to vector<32xbf16>
// CHECK:   %[[PH:.*]] = aievec.aie4.mul_ewise_bf16_f32 %[[AH]], %[[B]]
// CHECK:   %[[CH:.*]] = aievec.aie4.mul_ewise_f32 %[[WC]], %[[HALF]]
// CHECK:   %[[S2:.*]] = arith.addf %[[PH]], %[[CH]] : vector<32xf32>
// CHECK:   %[[S2B:.*]] = arith.bitcast %[[S2]] : vector<32xf32> to vector<32xi32>
// CHECK:   %[[RHB:.*]] = aievec.aie4.sel %[[S2B]], %{{.*}}, %{{.*}}
// CHECK:   %[[RH:.*]] = arith.bitcast %[[RHB]] : vector<32xi32> to vector<32xf32>
// CHECK:   %[[RS:.*]] = aievec.aie4.mul_ewise_f32 %[[RH]], %[[TWO]]
// CHECK:   %[[CB:.*]] = arith.bitcast %[[WC]] : vector<32xf32> to vector<32xi32>
// CHECK:   %[[C2:.*]] = arith.shli %[[CB]], %[[ONE]]
// CHECK:   %[[CFIN:.*]] = aievec.aie4.cmp %[[C2]], %[[INF2]][pred = <lt>, signed = false]
// CHECK:   %[[RSB:.*]] = arith.bitcast %[[RS]] : vector<32xf32> to vector<32xi32>
// CHECK:   %[[REP:.*]] = aievec.aie4.sel %[[CB]], %[[RSB]], %[[CFIN]]
// CHECK:   %[[FIX:.*]] = aievec.aie4.sel %[[REP]], %[[RB]], %[[PFIN]]
// CHECK:   %[[BFIN:.*]] = aievec.aie4.cmp %{{.*}}, %[[INF2]][pred = <lt>, signed = false]
// CHECK:   %[[SELB:.*]] = aievec.aie4.sel %[[RB]], %[[FIX]], %[[BFIN]]
// CHECK:   %[[AFIN:.*]] = aievec.aie4.cmp %{{.*}}, %[[INF2]][pred = <lt>, signed = false]
// CHECK:   %[[OUT:.*]] = aievec.aie4.sel %[[RB]], %[[SELB]], %[[AFIN]]
// CHECK:   scf.yield %[[OUT]] : vector<32xi32>
// CHECK: } else {
// CHECK:   scf.yield %[[RB]] : vector<32xi32>
// CHECK: }
// CHECK: %[[R:.*]] = arith.bitcast %[[RES]] : vector<32xi32> to vector<32xf32>
// CHECK: arith.truncf %[[R]] : vector<32xf32> to vector<32xbf16>
// CHECK-NOT: vector.fma
// CHECK-NOT: mac_ewise
func.func @fma_bf16_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xbf16>) -> vector<32xbf16> {
  %r = vector.fma %a, %b, %c : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// A 16-lane bf16 fma is computed on 32 lanes (repeated) by the native
// lowering; an f32 fma has none.
// CHECK-LABEL: @fma_unclaimed
// CHECK: vector.shuffle %{{.*}}, %{{.*}} [0, 1, {{.*}}, 30, 31] : vector<16xbf16>, vector<16xbf16>
// CHECK: aievec.aie4.mul_ewise_bf16_f32 %{{.*}}, %{{.*}} : vector<32xbf16>, vector<32xf32>
// CHECK: vector.extract_strided_slice %{{.*}} offsets = [0], sizes = [16], strides = [1] : vector<32xbf16> to vector<16xbf16>
// CHECK: vector.fma {{.*}} : vector<32xf32>
// CHECK-NOT: vector.fma {{.*}} : vector<16xbf16>
func.func @fma_unclaimed(%a: vector<16xbf16>, %f: vector<32xf32>) -> (vector<16xbf16>, vector<32xf32>) {
  %0 = vector.fma %a, %a, %a : vector<16xbf16>
  %1 = vector.fma %f, %f, %f : vector<32xf32>
  return %0, %1 : vector<16xbf16>, vector<32xf32>
}

// -----

// Only the 32-lane rank-1 shape has the native conversions.
// CHECK-LABEL: @addsub_unclaimed
// CHECK: arith.addf {{.*}} : vector<64xbf16>
// CHECK: arith.subf {{.*}} : vector<2x32xbf16>
// CHECK: arith.addf {{.*}} : bf16
// CHECK-NOT: aievec.aie4.conv_bf16_f32
func.func @addsub_unclaimed(%a: vector<64xbf16>, %b: vector<2x32xbf16>, %s: bf16)
    -> (vector<64xbf16>, vector<2x32xbf16>, bf16) {
  %0 = arith.addf %a, %a : vector<64xbf16>
  %1 = arith.subf %b, %b : vector<2x32xbf16>
  %2 = arith.addf %s, %s : bf16
  return %0, %1, %2 : vector<64xbf16>, vector<2x32xbf16>, bf16
}

// -----

// An f32 MAC chain whose operands are widened bf16 still fuses; the bf16
// rewrite only claims adds whose result is bf16.
// CHECK-LABEL: @bf16_mac_chain_still_fuses
// CHECK: aievec.aie4.mac_ewise_bf16_f32
// CHECK-NOT: arith.truncf
func.func @bf16_mac_chain_still_fuses(%a: vector<32xbf16>, %b: vector<32xbf16>,
                                      %acc: vector<32xf32>) -> vector<32xf32> {
  %wa = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %wb = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %m = arith.mulf %wa, %wb fastmath<contract> : vector<32xf32>
  %r = arith.addf %acc, %m fastmath<contract> : vector<32xf32>
  return %r : vector<32xf32>
}
