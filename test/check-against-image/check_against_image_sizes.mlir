// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-create-pathfinder-flows,aie-assign-lock-ids,aie-assign-bd-ids,aie-assign-buffer-addresses))' %S/Inputs/light.mlir -o %t.image.mlir
// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-create-pathfinder-flows,aie-assign-lock-ids,aie-assign-bd-ids,aie-assign-buffer-addresses))' %S/Inputs/narrow.mlir -o %t.stream.mlir
// RUN: not aie-opt --aie-check-against-image=image=%t.image.mlir %t.stream.mlir -o /dev/null 2>&1 | FileCheck %s

// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Inputs/narrow.mlir is light.mlir with each fifo object half as large: every
// buffer, lock, channel and BD id keeps its name and place, so a check of
// names and places alone passed it. A stream built from narrow for the image
// built from light would move 2048-element objects into cores whose locks and
// BDs expect 4096; the check names each buffer's and BD's bytes.

// CHECK:      error: this instruction stream would program resources its image ({{.*}}.image.mlir) does not have; {{[0-9]+}} differ:
// CHECK-DAG:    the bytes each BD of the chain moving in_a_cons_buff_{{[0-9]+}}{{.*}}: image 8192, 8192, this stream 4096, 4096
// CHECK-DAG:    buffer in_a_cons_buff_0 on (0, 2): image 8192 bytes, this stream 4096 bytes; its shape must be the image's
