// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The mode-independent vector fptosi/fptoui compile with Peano: the integer
// tests on the float bits stay native integer compares (no float compare is
// formed from them), and each conversion is two native conversions.
//
// REQUIRES: peano_aie4
// RUN: rm -rf fptoint_aie4_peano && mkdir -p fptoint_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --canonicalize \
// RUN:   --convert-func-to-llvm --convert-to-llvm=dynamic=true \
// RUN:   --convert-vector-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir -o fptoint_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 fptoint_aie4_peano/in.ll -o fptoint_aie4_peano/opt.ll
// RUN: FileCheck %s --check-prefix=IR --input-file=fptoint_aie4_peano/opt.ll \
// RUN:   --implicit-check-not=fcmp --implicit-check-not=fpclass \
// RUN:   --implicit-check-not=fptosi --implicit-check-not=fptoui \
// RUN:   --implicit-check-not=ctrl.reg
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj fptoint_aie4_peano/opt.ll -o fptoint_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn fptoint_aie4_peano/out.o \
// RUN:   | FileCheck %s

// IR-LABEL: define {{.*}} @fptosi(
// IR-COUNT-2: call <32 x i32> @llvm.aie4.v32float.to.v32int32
// IR-LABEL: define {{.*}} @fptoui(
// IR-COUNT-2: call <32 x i32> @llvm.aie4.v32float.to.v32int32

// CHECK-LABEL: <fptosi>:
// CHECK-COUNT-2: vconv.i32.fp32
// CHECK-LABEL: <fptoui>:
// CHECK-COUNT-2: vconv.i32.fp32
func.func @fptosi(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptosi %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}

func.func @fptoui(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = arith.fptoui %a : vector<32xf32> to vector<32xi32>
  return %0 : vector<32xi32>
}
