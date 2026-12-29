; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
;
; A merge-mode kernel whose names and strings read like float types and special
; float literals. Owned by peano_compat_special_float_names.mlir: aiecc's
; LLVM reprints the 0x literals below as '+inf' and '-qnan', and the rewrite
; back must leave '%half', '%-qnan' and the string as they are.

target triple = "aie2p"

@kernel_note = constant [11 x i8] c"float +qnan"

define linkonce_odr void @names_kernel(ptr %buf) #0 {
entry:
  %half = load float, ptr %buf, align 4
  %is_inf = fcmp oeq float %half, 0x7FF0000000000000
  %-qnan = select i1 %is_inf, float 0xFFF8000000000000, float %half
  store float %-qnan, ptr %buf, align 4
  ret void
}

attributes #0 = { alwaysinline nounwind }
