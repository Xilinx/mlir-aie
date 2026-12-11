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
	nopa	;		nopb	;		nops	;		movxm	p0, #b41;		nopv
	movxm	p0, #b42
	mova	r0, #0x0;		movxm	p2, #b43
	movxm	p0, #b44;		vmul.f	dm2, x2, x2, r11
	mova	r11, #-0x1;		st	 r15, [sp, #-32];		movxm	p7, #b45
	vlda.conv.fp32.bf16	 bmll4, [p1], #0x20;		movxm	p0, #b46;		vadd.f	dm0, dm3, dm4, r5
	vldb	 wl8, [p1], #0x20;		movxm	p0, #b47;		vmul.f	dm1, x8, x0, r3
	vlda	 x4, [p1], #0x40;		vldb	 x6, [p2], #0x40;		movxm	p0, #b48;		vmul.f	dm1, x6, x4, r4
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
