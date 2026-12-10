# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Staging layout of the region lowering, checked on the IR: every staging
# chunk's index and column pair, for each dense format, with and without an
# accumulator, signed and unsigned B, a transposed producer and the semantic
# op.

# RUN: rm -rf mmac_aie4_staging_layout && mkdir -p mmac_aie4_staging_layout
# RUN: %python %s emit > mmac_aie4_staging_layout/in.mlir
# RUN: aie-opt mmac_aie4_staging_layout/in.mlir -split-input-file \
# RUN:   -convert-aievec-to-llvm="aie-target=aie4" > mmac_aie4_staging_layout/out.mlir
# RUN: %python %s check mmac_aie4_staging_layout/out.mlir
# RUN: grep -c "staging.to.matrix" mmac_aie4_staging_layout/out.mlir | FileCheck %s --check-prefix=COMMITS

# COMMITS: {{^}}20{{$}}

import sys

# Register the custom AIEVec types and attributes used elsewhere in the input.
from aie.dialects import aievec  # noqa: F401
from aie.extras.context import mlir_mod_ctx
from aie.ir import IntegerAttr, Module, VectorType

FORMATS = {
    # name: element, K, accumulator element
    "bf16": ("bf16", 32, "f32"),
    "int8": ("i8", 64, "i32"),
    "int4": ("i4", 128, "i32"),
    "fp8": ("f8E4M3FN", 64, "f32"),
}


def emit():
    """Print one module per format of region-form and semantic MMACs."""
    modules = []
    for fmt, (elt, k, acc) in FORMATS.items():
        a, b, bt, c = (
            f"vector<{k}x{elt}>",
            f"vector<{k}x64x{elt}>",
            f"vector<64x{k}x{elt}>",
            f"vector<64x{acc}>",
        )
        integer = acc == "i32"

        def signs(lhs, rhs):
            return f" {{lhs_signed = {lhs}, rhs_signed = {rhs}}}" if integer else ""

        def region(signed):
            return f" attributes {{rhs_signed = {signed}}}" if integer else ""

        funcs = [
            # Signed B with an accumulator.
            f"""func.func @{fmt}(%a: {a}, %b: {b}, %c: {c}) -> {c} {{
  %r = aievec.aie4.matrix_region {fmt} %b : {b}, %c : {c} -> {c}{region("true")} {{
  ^bb0(%acc: {c}):
    %x = aievec.aie4.mmac {fmt} %a, %acc{signs("false", "true")} : {a}, {c} -> {c}
    aievec.aie4.matrix_yield %x : {c}
  }}
  return %r : {c}
}}""",
            # Unsigned B without an accumulator.
            f"""func.func @{fmt}_zero_acc(%a: {a}, %b: {b}) -> {c} {{
  %r = aievec.aie4.matrix_region {fmt} %b : {b} -> {c}{region("false")} {{
    %x = aievec.aie4.mmac {fmt} %a{signs("true", "false")} : {a} -> {c}
    aievec.aie4.matrix_yield %x : {c}
  }}
  return %r : {c}
}}""",
            # B produced by a transpose of a column-major tile.
            f"""func.func @{fmt}_column_major(%a: {a}, %bt: {bt}, %c: {c}) -> {c} {{
  %b = vector.transpose %bt, [1, 0] : {bt} to {b}
  %r = aievec.aie4.matrix_region {fmt} %b : {b}, %c : {c} -> {c}{region("true")} {{
  ^bb0(%acc: {c}):
    %x = aievec.aie4.mmac {fmt} %a, %acc{signs("true", "true")} : {a}, {c} -> {c}
    aievec.aie4.matrix_yield %x : {c}
  }}
  return %r : {c}
}}""",
            # A body that yields the accumulator unchanged.
            f"""func.func @{fmt}_yield_block_arg(%b: {b}, %c: {c}) -> {c} {{
  %r = aievec.aie4.matrix_region {fmt} %b : {b}, %c : {c} -> {c}{region("true")} {{
  ^bb0(%acc: {c}):
    aievec.aie4.matrix_yield %acc : {c}
  }}
  return %r : {c}
}}""",
            # The semantic op, expanded and lowered by the same pass.
            f"""func.func @{fmt}_matmul(%a: vector<2x{k}x{elt}>, %b: {b}, %c: vector<2x64x{acc}>) -> vector<2x64x{acc}> {{
  %0 = aievec.aie4.matmul %a, %b, %c{signs("true", "true")} : vector<2x{k}x{elt}>, {b} into vector<2x64x{acc}>
  return %0 : vector<2x64x{acc}>
}}""",
        ]
        modules.append("\n\n".join(funcs))
    print("\n\n// -----\n\n".join(modules))


def check_block(block):
    chunks = 0
    for op in block.operations:
        name = op.operation.name
        if name.startswith("xllvm.intr.aie4.insert.staging."):
            chunk, index = op.operands
            index = IntegerAttr(index.owner.attributes["value"]).value
            assert index == chunks, f"expected chunk {chunks}, got {index}"
            shuffle = chunk.owner
            assert shuffle.name == "vector.shuffle"
            columns = []
            for half in shuffle.operands:
                extract = half.owner
                if extract.name == "vector.bitcast":
                    extract = extract.operands[0].owner
                assert extract.name == "vector.extract"
                columns.append(extract.operands[0])
            assert columns[0] == columns[1], "columns must come from the same B tile"
            assert columns[0].owner.name == "vector.transpose"
            assert list(columns[0].owner.attributes["permutation"]) == [1, 0]
            for j, half in enumerate(shuffle.operands):
                extract = half.owner
                if extract.name == "vector.bitcast":
                    extract = extract.operands[0].owner
                assert list(extract.attributes["static_position"]) == [2 * index + j]
            lanes = VectorType(chunk.type).shape[0]
            mask = list(shuffle.attributes["mask"])
            assert mask == list(range(lanes)), "column halves must concatenate in order"
            chunks += 1
        elif name.startswith("xllvm.intr.aie4.staging.to.matrix."):
            assert chunks == 32, f"commit after {chunks} chunks, expected 32"
            chunks = 0
        for region in op.regions:
            for nested in region.blocks:
                check_block(nested)
    assert chunks == 0, "staging inserts without a commit"


def check(path):
    """Check every staging chunk's index and column pair in lowered IR."""
    with open(path) as source, mlir_mod_ctx(allow_unregistered_dialects=True):
        # -split-input-file emits multiple modules separated by this marker.
        modules = [
            Module.parse(part)
            for part in source.read().split("// -----")
            if part.strip()
        ]
        for module in modules:
            module.operation.verify()
            check_block(module.body)


if sys.argv[1] == "emit":
    emit()
else:
    check(sys.argv[2])
