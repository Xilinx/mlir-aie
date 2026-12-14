//===- aie4_core_entry_modes_invalid.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A core has one value of each mode register; conflicting needs, a stated
// mode next to a mode-register write, or a signed float -> int conversion
// next to a possible symmetric-saturation write, are rejected.
//
// RUN: aie-opt --aie-standard-lowering --split-input-file --verify-diagnostics %s

module @two_rnd {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    // expected-error@+1 {{'aie.core' op holds ops that need different rounding modes (crRnd = 9 and crRnd = 12); a core has one crRnd}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crRnd = 9 (pos_inf)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      // expected-note@+1 {{needs crRnd = 12 (conv_even)}}
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}

// -----

module @stated_vs_truncf {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf32>
    // expected-error@+1 {{'aie.core' op holds an op that needs crRnd = 0 (floor) and one that rounds to nearest even (crRnd = 12); a core has one crRnd}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crRnd = 0 (floor)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %v = memref.load %f[%c0] : memref<16xf32>
      // expected-note@+1 {{needs crRnd = 12}}
      %h = arith.truncf %v : f32 to bf16
      aie.end
    }
  }
}

// -----

module @stated_vs_llvm_fptrunc {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf32>
    // expected-error@+1 {{'aie.core' op holds an op that needs crRnd = 0 (floor) and one that rounds to nearest even (crRnd = 12); a core has one crRnd}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crRnd = 0 (floor)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %v = memref.load %f[%c0] : memref<16xf32>
      // expected-note@+1 {{needs crRnd = 12}}
      %h = llvm.fptrunc %v : f32 to bf16
      aie.end
    }
  }
}

// -----

module @stated_vs_llvm_fadd {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf16>
    // expected-error@+1 {{'aie.core' op holds an op that needs crRnd = 0 (floor) and one that rounds to nearest even (crRnd = 12); a core has one crRnd}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crRnd = 0 (floor)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %f[%c0] : memref<16xf16>, vector<16xf16>
      // expected-note@+1 {{needs crRnd = 12}}
      %h = llvm.fadd %v, %v : vector<16xf16>
      aie.end
    }
  }
}

// -----

module @stated_with_llvm_fneg {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf16>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %f[%c0] : memref<16xf16>, vector<16xf16>
      %h = llvm.fneg %v : vector<16xf16>
      aie.end
    }
  }
}

// -----

// The bf16 reader is in a callee.
module @fptosi_vs_bf16 {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    func.func private @half(%x : bf16) -> bf16 {
      // expected-note@+1 {{needs crRnd = 12}}
      %y = arith.mulf %x, %x : bf16
      return %y : bf16
    }
    // expected-error@+1 {{'aie.core' op holds an op that needs crRnd = 2 (sym_floor) and one that rounds to nearest even (crRnd = 12)}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %x = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{needs crRnd = 2 (sym_floor)}}
      %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
      %b = arith.constant 1.0 : bf16
      %y = func.call @half(%b) : (bf16) -> bf16
      aie.end
    }
  }
}

// -----

// int -> bf16 and math on bf16 also round by crRnd.
module @sitofp_bf16 {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<32xi32>
    // expected-error@+1 {{one that rounds to nearest even}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %n = memref.load %a[%c0] : memref<32xi32>
      // expected-note@+1 {{needs crRnd = 12}}
      %s = arith.sitofp %n : i32 to bf16
      %e = math.exp %s : bf16
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      // expected-note@+1 {{needs crRnd = 9 (pos_inf)}}
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<32xi32> -> vector<32xi16>
      aie.end
    }
  }
}

// -----

// A bf16 vector reduction is computed in f32 and narrowed after each step.
module @fptosi_vs_bf16_reduction {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<32xbf16>
    // expected-error@+1 {{'aie.core' op holds an op that needs crRnd = 2 (sym_floor) and one that rounds to nearest even (crRnd = 12)}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %x = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{needs crRnd = 2 (sym_floor)}}
      %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
      %b = vector.load %h[%c0] : memref<32xbf16>, vector<32xbf16>
      // expected-note@+1 {{needs crRnd = 12}}
      %s = vector.reduction <add>, %b : vector<32xbf16> into bf16
      aie.end
    }
  }
}

// -----

// A function whose address the core takes counts as reached.
module @addressof_conflict {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    llvm.func @helper(%acc : vector<64xi32>) -> vector<64xi8> {
      // expected-note@+1 {{needs crRnd = 12 (conv_even)}}
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>} : vector<64xi32> -> vector<64xi8>
      llvm.return %y : vector<64xi8>
    }
    // expected-error@+1 {{'aie.core' op holds ops that need different rounding modes (crRnd = 9 and crRnd = 12); a core has one crRnd}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %p = llvm.mlir.addressof @helper : !llvm.ptr
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crRnd = 9 (pos_inf)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      %y = llvm.call %p(%acc) : !llvm.ptr, (vector<64xi32>) -> vector<64xi8>
      aie.end
    }
  }
}

// -----

module @two_sat {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    // expected-error@+1 {{'aie.core' op holds ops that need different saturation modes (crSat = 1 and crSat = 0); a core has one crSat}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crSat = 1 (saturate)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      // expected-note@+1 {{needs crSat = 0 (truncate)}}
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<truncate>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}

// -----

module @symmetric_vs_fptosi {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    // expected-error@+1 {{'aie.core' op holds an op that needs crSat = 3 (symmetric) and a signed float -> int conversion, which would then clip -2^31}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{needs crSat = 3 (symmetric)}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<symmetric>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{needs crSat bit 1 clear}}
      %i = aievec.aie4.conv_f32_i32 %v : vector<32xf32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// A modeless signed float -> int conversion needs crSat bit 1 clear, which a
// write of crSat = 3 sets.
module @fptosi_vs_symmetric_write {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    %i = aie.buffer(%t) {sym_name = "i"} : memref<32xi32>
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    // expected-error@+1 {{'aie.core' op holds a signed float -> int conversion, which needs crSat bit 1 clear, and an op that may set it}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 45 : i32
      %m = arith.constant 3 : i32
      // expected-note@+1 {{may set crSat bit 1}}
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{needs crSat bit 1 clear}}
      %y = aievec.aie4.conv_f32_i32 %v : vector<32xf32>, vector<32xi32>
      vector.store %y, %i[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// The same for a write of a register that is not known.
module @fptosi_vs_unknown_write {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    %i = aie.buffer(%t) {sym_name = "i"} : memref<32xi32>
    %n = aie.buffer(%t) {sym_name = "n"} : memref<1xi32>
    // expected-error@+1 {{'aie.core' op holds a signed float -> int conversion, which needs crSat bit 1 clear, and an op that may set it}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %r = memref.load %n[%c0] : memref<1xi32>
      %m = arith.constant 3 : i32
      // expected-note@+1 {{may set crSat bit 1}}
      llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%r, %m) : (i32, i32) -> ()
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{needs crSat bit 1 clear}}
      %y = aievec.aie4.conv_f32_i32 %v : vector<32xf32>, vector<32xi32>
      vector.store %y, %i[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// A truncation that names to_nearest_even states crRnd = 12.
module @truncf_rne_and_write {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    // expected-error@+1 {{'aie.core' op holds an op that states a mode, which core entry establishes, and an op that may write the mode registers}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 46 : i32
      %m = arith.constant 0 : i32
      // expected-note@+1 {{may write crRnd or crSat}}
      llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%r, %m) : (i32, i32) -> ()
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      // expected-note@+1 {{states a mode}}
      %h = arith.truncf %v to_nearest_even : vector<32xf32> to vector<32xbf16>
      aie.end
    }
  }
}

// -----

// A callee's truncation keeps its stated mode until every core is checked,
// so a later core that writes the mode registers is still caught.
module @shared_truncf_rne_write_in_later_core {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %f2 = aie.buffer(%t2) {sym_name = "f2"} : memref<32xf32>
    %f3 = aie.buffer(%t3) {sym_name = "f3"} : memref<32xf32>
    func.func private @helper(%x : vector<32xf32>) -> vector<32xbf16> {
      // expected-note@+1 {{states a mode}}
      %y = arith.truncf %x to_nearest_even : vector<32xf32> to vector<32xbf16>
      return %y : vector<32xbf16>
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %x = vector.load %f2[%c0] : memref<32xf32>, vector<32xf32>
      %y = func.call @helper(%x) : (vector<32xf32>) -> vector<32xbf16>
      aie.end
    }
    // expected-error@+1 {{'aie.core' op holds an op that states a mode, which core entry establishes, and an op that may write the mode registers}}
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 46 : i32
      %m = arith.constant 0 : i32
      // expected-note@+1 {{may write crRnd or crSat}}
      llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%r, %m) : (i32, i32) -> ()
      %x = vector.load %f3[%c0] : memref<32xf32>, vector<32xf32>
      %y = func.call @helper(%x) : (vector<32xf32>) -> vector<32xbf16>
      aie.end
    }
  }
}

// -----

module @stated_and_write {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    // expected-error@+1 {{'aie.core' op holds an op that states a mode, which core entry establishes, and an op that may write the mode registers}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{states a mode}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      %r = arith.constant 46 : i32
      %m = arith.constant 0 : i32
      // expected-note@+1 {{may write crRnd or crSat}}
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      aie.end
    }
  }
}

// -----

// The same for inline assembly in a function the core calls.
module @stated_and_asm {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    func.func private @helper() {
      // expected-note@+1 {{may write crRnd or crSat}}
      llvm.inline_asm has_side_effects "nop", "" : () -> ()
      return
    }
    // expected-error@+1 {{and an op that may write the mode registers}}
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-note@+1 {{states a mode}}
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      func.call @helper() : () -> ()
      aie.end
    }
  }
}

// -----

module @truncf_downward {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = memref.load %f[%c0] : memref<16xf32>
      // expected-error@+1 {{'arith.truncf' op rounds downward, but AIE4 cores round float narrowing to nearest even (crRnd = 12)}}
      %h = arith.truncf %v downward : f32 to bf16
      aie.end
    }
  }
}
