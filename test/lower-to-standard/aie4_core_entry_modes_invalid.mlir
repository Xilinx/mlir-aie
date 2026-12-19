//===- aie4_core_entry_modes_invalid.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An aie4.modes dictionary that names an unknown register or gives a value
// of the wrong kind is reported on its core.
//
// RUN: aie-opt --aie-standard-lowering --split-input-file --verify-diagnostics %s

module @not_a_dictionary {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' must be a dictionary of mode register values, got 12 : i32}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = 12 : i32}
  }
}

// -----

module @unknown_register {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' names "crSrsMode", which is not crRnd, crSat, crVecRnd, crVecSat, crFPConvSat or crFPOrder}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crSrsMode = 0 : i32}}
  }
}

// -----

module @rounding_as_integer {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' sets crRnd to 9 : i32, but expects an #aievec.aie4_rnd rounding mode}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crRnd = 9 : i32}}
  }
}

// -----

module @rounding_for_saturation {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' sets crVecSat to #aievec.aie4_rnd<floor>, but expects an #aievec.aie4_sat saturation mode}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crVecSat = #aievec.aie4_rnd<floor>}}
  }
}

// -----

module @one_bit_out_of_range {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' sets crFPOrder to 2 : i32, but expects an i32, 0 or 1}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crFPOrder = 2 : i32}}
  }
}

// -----

module @two_bits_out_of_range {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' sets crFPConvSat to 4 : i32, but expects an i32 from 0 to 3}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crFPConvSat = 4 : i32}}
  }
}

// -----

module @two_bits_wrong_type {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' sets crFPConvSat to true, but expects an i32 from 0 to 3}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crFPConvSat = true}}
  }
}

// -----

module @not_aie4 {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    // expected-error@+1 {{'aie.core' op 'aie4.modes' applies only to AIE4 cores}}
    aie.core(%t) {
      aie.end
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<pos_inf>}}
  }
}

// -----

// Stochastic rounding (16) and saturation encoding 2 have no enum value.
module @stochastic {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    aie.core(%t) {
      aie.end
    // expected-error@+2 {{expected ::xilinx::aievec::AIE4RoundingMode to be one of: floor, ceil, sym_floor, sym_ceil, neg_inf, pos_inf, sym_zero, sym_inf, conv_even, conv_odd}}
    // expected-error@+1 {{failed to parse AIEVec_AIE4RoundingModeAttr parameter 'value' which is to be a `::xilinx::aievec::AIE4RoundingMode`}}
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<stochastic>}}
  }
}

// -----

module @saturation_two {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    aie.core(%t) {
      aie.end
    // expected-error@+2 {{expected valid keyword or string}}
    // expected-error@+1 {{failed to parse AIEVec_AIE4SaturationModeAttr parameter 'value' which is to be a `::xilinx::aievec::AIE4SaturationMode`}}
    } {aie4.modes = {crSat = #aievec.aie4_sat<2>}}
  }
}
