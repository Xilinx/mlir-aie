// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A truncation that names to_nearest_even states crRnd = 12, so a write of
// the mode registers before it voids the assumption, as for any stated mode.
// RUN: aie-opt %s -verify-diagnostics -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:12"

func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func @write_then_trunc(%x: vector<32xf32>) -> vector<32xbf16> {
  %reg = arith.constant 46 : i32
  %floor = arith.constant 0 : i32
  // expected-note@+1 {{may write crRnd or crSat}}
  func.call @llvm.aie4.set.ctrl.reg(%reg, %floor) : (i32, i32) -> ()
  // expected-error@+1 {{'arith.truncf' op relies on aie4-assume-modes at function entry, but a function that reaches it may change crRnd or crSat first}}
  %b = arith.truncf %x to_nearest_even : vector<32xf32> to vector<32xbf16>
  return %b : vector<32xbf16>
}
