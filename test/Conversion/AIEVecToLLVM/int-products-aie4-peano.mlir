// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Every surviving widened product reaches native instructions.
// REQUIRES: peano_aie4
// RUN: rm -rf int_products_aie4_peano && mkdir -p int_products_aie4_peano
// RUN: aie-opt %S/../VectorToAIEVec/aie4-int-products.mlir --convert-vector-to-aievec="aie-target=aie4b" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4b" --convert-func-to-llvm \
// RUN:   --convert-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o int_products_aie4_peano/int_products.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn int_products_aie4_peano/int_products.o | FileCheck %s
// CHECK-LABEL: <two_products>:
// CHECK: vmac
// CHECK-LABEL: <shared_product>:
// CHECK: vmac
// CHECK-LABEL: <doubled_product>:
// CHECK: vmac
// CHECK-LABEL: <i16_product>:
// CHECK: vmac
// CHECK-LABEL: <two_fused_uses>:
// CHECK: vmac
