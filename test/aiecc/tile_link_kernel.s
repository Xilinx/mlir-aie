// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An object brought in with INPUT() that refers to a symbol the scripts place.
	.data
	.globl	kernel_ref
	.p2align	2
kernel_ref:
	.long	b46
