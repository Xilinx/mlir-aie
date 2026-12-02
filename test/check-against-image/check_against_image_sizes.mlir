// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-create-pathfinder-flows,aie-assign-lock-ids,aie-assign-bd-ids,aie-assign-buffer-addresses))' %S/Inputs/light.mlir -o %t.image.mlir
// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-create-pathfinder-flows,aie-assign-lock-ids,aie-assign-bd-ids,aie-assign-buffer-addresses))' %S/Inputs/narrow.mlir -o %t.narrow.mlir
// RUN: not aie-opt --aie-check-against-image=image=%t.image.mlir %t.narrow.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=NARROW
// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-create-pathfinder-flows,aie-assign-lock-ids,aie-assign-bd-ids,aie-assign-buffer-addresses))' %S/Inputs/walked.mlir -o %t.walked.mlir
// RUN: not aie-opt --aie-check-against-image=image=%t.image.mlir %t.walked.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=WALKED

// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A stream whose buffers, locks, channels and BD ids keep their names and
// places passed a check of names and places alone. Inputs/narrow.mlir is
// light.mlir at half its objects: a stream built from it would move
// 2048-element objects into cores whose locks and BDs expect 4096; the check
// names each buffer's and each chain's BD bytes. Inputs/walked.mlir keeps every
// byte count but lands in_a's objects in another order; the check names the
// chain's BD sizes and strides.

// NARROW:      error: this instruction stream would program resources its image ({{.*}}.image.mlir) does not have; 6 differ:
// NARROW-DAG:    what each BD of the chain moving in_a__cons__buf0@0, in_a__cons__buf1@0 at (0, 2) S2MM 0 moves: image 8192 bytes; 8192 bytes, this stream 4096 bytes; 4096 bytes
// NARROW-DAG:    what each BD of the chain moving in_b__cons__buf0@0, in_b__cons__buf1@0 at (0, 2) S2MM 1 moves: image 8192 bytes; 8192 bytes, this stream 4096 bytes; 4096 bytes
// NARROW-DAG:    buffer in_a__cons__buf0 on (0, 2): image 8192 bytes, this stream 4096 bytes; its shape must be the image's
// NARROW-DAG:    buffer in_a__cons__buf1 on (0, 2): image 8192 bytes, this stream 4096 bytes; its shape must be the image's
// NARROW-DAG:    buffer in_b__cons__buf0 on (0, 2): image 8192 bytes, this stream 4096 bytes; its shape must be the image's
// NARROW-DAG:    buffer in_b__cons__buf1 on (0, 2): image 8192 bytes, this stream 4096 bytes; its shape must be the image's

// WALKED:      error: this instruction stream would program resources its image ({{.*}}.image.mlir) does not have; 1 differ:
// WALKED-NEXT:   what each BD of the chain moving in_a__cons__buf0@0, in_a__cons__buf1@0 at (0, 2) S2MM 0 moves: image 8192 bytes; 8192 bytes, this stream 8192 bytes in sizes [2, 32, 64] strides [64, 128, 1]; 8192 bytes in sizes [2, 32, 64] strides [64, 128, 1]
