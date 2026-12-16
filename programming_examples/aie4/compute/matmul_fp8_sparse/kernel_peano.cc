//===- kernel_peano.cc - MMAC fp8*fp8 sparse matmul (Peano) ---*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Peano port of kernel.cc: same entry points (matmul, matmul_hw), operand
// layouts and semantics, on Peano builtins. Peano cannot select a builtin that
// writes sparsity rows zqa.r0..r5 (load_staging(B, mask), load_staging_sparse,
// insert_staging_sparsity) and has no function-body inline asm, so B is staged
// with the one-argument load_staging and the rows are loaded by the assembly
// helper below (chess's vldb sequence); see the staging note in kernel.cc.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

// load_sparsity_rows(mask): vldb the six 128-byte rows at mask (in p0) into
// zqa.r0..r5. The trailing nops let the loads land before the caller's
// staging_to_matrix. It uses no stack, and its .stack_sizes entry tells
// aiecc so, as -fstack-size-section would for a C function.
asm(R"(
  .section .text.load_sparsity_rows,"ax",@progbits
  .globl load_sparsity_rows
  .type load_sparsity_rows,@function
  .p2align 4
load_sparsity_rows:
  vldb zqa.r0, [p0, #0x0]
  vldb zqa.r1, [p0, #0x80]
  vldb zqa.r2, [p0, #0x100]
  vldb zqa.r3, [p0, #0x180]
  vldb zqa.r4, [p0, #0x200]
  vldb zqa.r5, [p0, #0x280]
  nop
  nop
  nop
  nop
  nop
  nop
  nop
  nop
  ret lr
  nop
  nop
  nop
  nop
  nop
  .size load_sparsity_rows, .-load_sparsity_rows
  .section .stack_sizes,"o",@progbits,.text.load_sparsity_rows
  .long load_sparsity_rows
  .byte 0
  .text
)");

extern "C" {
void load_sparsity_rows(const uint32_t *mask);
void matmul(int8_t *__restrict A, int8_t *__restrict B, float *__restrict C,
            uint32_t *__restrict mask);
void matmul_hw(int8_t *__restrict AM, int8_t *__restrict B,
               float *__restrict C);
}

void matmul(int8_t *__restrict A, int8_t *__restrict B, float *__restrict C,
            uint32_t *__restrict mask) {
  constexpr unsigned int M = 4;

  // kernel.cc's load_staging(B, mask) in two steps: B (32 x v128), then the
  // six sparsity rows; see load_sparsity_rows above.
  load_staging((v128float8 *)B);
  load_sparsity_rows(mask);

  // Copy data + mask into the QF_Zb sparse matrix register.
  staging_to_matrix_m128x64float8_sparse();

  // MAC: each A row supplies its 128 dense fp8 activations.
  v64accfloat acc[M];
#pragma clang loop unroll(full)
  for (unsigned int i = 0; i < M; i++) {
    v128float8 Xbuff = *((v128float8 *)(A + i * 128));
    acc[i] = mac_conf(Xbuff, undef_v64accfloat(), /*zero_acc=*/1);
  }

  v64accfloat *__restrict pOut = (v64accfloat *)C;
#pragma clang loop unroll(full)
  for (unsigned l = 0; l < M; l++)
    *pOut++ = acc[l];
}

// Hardware (npu3) entry point; see matmul_hw in kernel.cc.
void matmul_hw(int8_t *__restrict AM, int8_t *__restrict B,
               float *__restrict C) {
  matmul(AM, B, C, (uint32_t *)(AM + 512));
}
