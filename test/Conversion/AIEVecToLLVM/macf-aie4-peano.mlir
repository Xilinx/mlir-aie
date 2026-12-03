// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The float multiply and MAC matches compile with Peano: a fused MAC is one
// vmac.f, and an unfused one a vmul.f and a vadd.f.
// REQUIRES: peano_aie4
// RUN: rm -rf macf_aie4_peano && mkdir -p macf_aie4_peano
// RUN: aie-opt %S/../../dialect/AIEVec/target-parsing-aie4b-lower-macf.mlir \
// RUN:   --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o macf_aie4_peano/macf.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn macf_aie4_peano/macf.o | FileCheck %s
// CHECK-LABEL: <f32_mac_contract_fuses>:
// CHECK-NOT: vmul.f
// CHECK: vmac.f
// CHECK-LABEL: <f32_mac_no_contract_does_not_fuse>:
// CHECK: vmul.f
// CHECK: vadd.f
// CHECK-LABEL: <bf16_mul_widened_no_contract_needed>:
// CHECK-NOT: vconv
// CHECK: vmul.f
// CHECK-LABEL: <bf16_mac_contract_fuses>:
// CHECK-NOT: vconv
// CHECK: vmac.f
// CHECK-LABEL: <bf16_mac_no_contract_does_not_fuse>:
// CHECK: vmul.f
// CHECK: vadd.f
