# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# The unified lowering clones the design once per device, on several threads.
# A module body is a graph region, and these flows use tiles defined below
# them: each clone must use its own tiles, not add uses to the source's, which
# the other threads clone at the same time.

# RUN: rm -rf %t && mkdir -p %t
# RUN: %python %s > %t/design.mlir
# RUN: %aiecc --unified -j4 --get='perCoreArches_{0}.txt' --get='lowered_{0}.mlir' --tmpdir=%t/work --output-dir=%t/out %t/design.mlir
# RUN: ls %t/out/lowered_*.mlir | count 16

FLOWS, DEVICES = 2000, 16

print("module {")
for i in range(FLOWS):
    print(f"  aie.flow(%ta, DMA : 0, %tb, DMA : {i % 2})")
print("  %ta = aie.tile(0, 2)")
print("  %tb = aie.tile(0, 3)")
for d in range(DEVICES):
    print(f"  aie.device(npu2) @d{d} {{")
    print(f"    %t = aie.tile({d % 8}, 2)")
    print("    aie.core(%t) { aie.end }")
    print("  }")
print("}")
