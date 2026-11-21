<!---//===- README.md ---------------------------------------------*- Markdown -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//-->

# Column-split partition reset on NPU3

With `aiecc --expand-load-pdis`, each configuration of an AIE4 full ELF is
written in line after a partition reset. For a program whose entry device is a
pure dispatcher with one runtime sequence, on a multi-column partition, the
compiler splits each reset by column: column `c` resets on CERT uC `2c`, the
columns in parallel, between remote barriers. `--no-split-reset-by-column`
keeps every reset on uC 0. This test checks that both builds are exact on
hardware.

## Design

`npu3_reset_column_split_placed.py` emits two configurations over 1024 x i32,
both with cores in all three columns and flows between columns (AIE4 core tiles
have no shared neighbour memory, so every core-to-core objectFifo is a DMA
transfer):

* `@cfga`, `out = in + 1`: shim(0,0) -> memtile(0,1) -> core(0,2) `+1` ->
  core(1,2) `+0` -> core(2,2) `+0` -> memtile(2,1) -> shim(2,0)
* `@cfgb`, `out = in + 2`: shim(2,0) -> core(2,3) `+1` -> core(1,4) `+1` ->
  core(0,3) `+0` -> shim(0,0)

The entry `@main` is a pure dispatcher whose sequence `@seq(in, out_a, out_b,
out_a2)` configures and runs A, B, then A again. Each transition reloads a
configuration, so each is preceded by a reset of all three columns, with
different cores, DMA channels and routes live from the previous run.

The host, `test.cpp`, dispatches `main:seq` back to back: each run gets its
own input and poisoned outputs, and `out_a` and `out_a2` must be `in + 1` and
`out_b` `in + 2`. A reset that missed a column would leave a stale core,
channel or route and corrupt or hang a later configuration.

## Build and run

```bash
python npu3_reset_column_split_placed.py > design.mlir
aiecc --tmpdir=split --expand-load-pdis --get-full-elf \
  --full-elf-name=split.elf design.mlir
aiecc --tmpdir=nosplit --expand-load-pdis --no-split-reset-by-column \
  --get-full-elf --full-elf-name=nosplit.elf design.mlir
clang++ -std=c++17 test.cpp -o test.exe -I/opt/xilinx/xrt/include \
  -L/opt/xilinx/xrt/lib -lxrt_coreutil
./test.exe --elf split.elf --n 8
./test.exe --elf nosplit.elf --n 8
```

The lit test `run.lit` also checks the CERT assembly: the split build has
`.attach_to_group 2` and `4` and `REMOTE_BARRIER`s, the no-split build has no
`REMOTE_BARRIER`.

Keep runs bounded (`--n` is capped at 8): a wrong reset can leave the device
needing a reset.
