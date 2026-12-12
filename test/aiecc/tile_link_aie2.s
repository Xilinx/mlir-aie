// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// movxm loading script-placed symbols' addresses in several bundle formats,
// and a data word holding one.
	.text
	.globl	__start
	.globl	core
	.p2align	4
__start:
core:
	nopb	;		nopa	;		nops	;		movxm	p3, #b41;		nopv
	movxm	r13, #b42
	mova	r15, #0x1c0;		movxm	r18, #b44
	mova	r3, #0x1;		st	r17, [sp, #-60];		movxm	p4, #b46
	nopa	;		nopb	;		movxm	p1, #b49;		nops
	ret	lr
	nop
	nop
	nop
	nop
	nop
	.data
	.globl	table
	.p2align	2
table:
	.long	b41+0xc
