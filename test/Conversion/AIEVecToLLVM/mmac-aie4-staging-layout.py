# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Staging layout of the region lowering, checked on the IR: every staging
# chunk's index and contents, for each dense format, with and without an
# accumulator, signed and unsigned B, a transposed producer and the semantic
# op. The lowered IR is evaluated on a symbolic B, so a chunk must hold
# columns 2i and 2i+1 of B in K order whichever way it was transposed: by a
# vector.transpose of a column-major B, or by vshuffle zips of a row-major
# one (a zip interleaves the lanes of its two operands, the first operand's
# lanes even; _lo takes the lower half of each operand, _hi the upper).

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
from aie.ir import Block, BlockArgument, IntegerAttr, Module, VectorType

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


# Element widths in bits of the vector element types that appear.
WIDTHS = {"bf16": 16, "f16": 16, "f32": 32, "f8E4M3FN": 8}

# vshuffle zip modes: lane width in bits, and whether the upper half.
ZIPS = {
    66: (32, False),
    67: (32, True),
    82: (16, False),
    83: (16, True),
    98: (8, False),
    99: (8, True),
}


def nibbles(value):
    """The 4-bit pieces of one element of `value`'s vector type."""
    elt = str(VectorType(value.type).element_type)
    return (WIDTHS[elt] if elt in WIDTHS else int(elt.lstrip("iu"))) // 4


def symbolic_b(arg, column_major):
    """B as 4-bit pieces ("B", k, n, piece), in `arg`'s row-major order."""
    rows, cols = VectorType(arg.type).shape
    w = nibbles(arg)
    if column_major:
        return [
            ("B", k, n, q) for n in range(rows) for k in range(cols) for q in range(w)
        ]
    return [("B", k, n, q) for k in range(rows) for n in range(cols) for q in range(w)]


def evaluate(value, args, memo):
    """`value` as a flat list of 4-bit pieces of the symbolic B."""
    if isinstance(value.owner, Block):
        return args[BlockArgument(value).arg_number]
    key = value.get_name()
    if key in memo:
        return memo[key]
    op = value.owner
    name = op.name
    src = (
        [evaluate(o, args, memo) for o in op.operands]
        if name != "arith.constant"
        else []
    )
    if name == "vector.transpose":
        assert list(op.attributes["permutation"]) == [1, 0]
        rows, cols = VectorType(op.operands[0].type).shape
        w = nibbles(op.operands[0])
        x = src[0]
        out = [
            x[(r * cols + c) * w + q]
            for c in range(cols)
            for r in range(rows)
            for q in range(w)
        ]
    elif name == "vector.extract":
        (pos,) = list(op.attributes["static_position"])
        size = len(src[0]) // VectorType(op.operands[0].type).shape[0]
        out = src[0][pos * size : (pos + 1) * size]
    elif name == "vector.extract_strided_slice":
        (off,) = [IntegerAttr(x).value for x in op.attributes["offsets"]]
        (size,) = [IntegerAttr(x).value for x in op.attributes["sizes"]]
        w = nibbles(op.operands[0])
        out = src[0][off * w : (off + size) * w]
    elif name in ("vector.bitcast", "llvm.bitcast", "vector.shape_cast"):
        out = src[0]
    elif name == "vector.shuffle":
        w = nibbles(op.operands[0])
        both = src[0] + src[1]
        out = [both[m * w + q] for m in op.attributes["mask"] for q in range(w)]
    elif name == "xllvm.intr.aie4.vshuffle":
        bits, upper = ZIPS[IntegerAttr(op.attributes["mode"]).value]
        w = bits // 4
        lanes = len(src[0]) // w
        lo, hi = src
        half = range(lanes // 2, lanes) if upper else range(lanes // 2)
        out = [
            x for i in half for x in (lo[i * w : (i + 1) * w] + hi[i * w : (i + 1) * w])
        ]
    else:
        raise AssertionError(f"cannot evaluate {name}")
    memo[key] = out
    return out


def check_func(func):
    body = func.regions[0].blocks[0]
    name = str(func.attributes["sym_name"]).strip('"')
    column_major = name.endswith("_column_major")
    # B is the first argument of @*_yield_block_arg and the second elsewhere.
    b_arg = 0 if name.endswith("_yield_block_arg") else 1
    args = {b_arg: symbolic_b(body.arguments[b_arg], column_major)}
    memo = {}
    chunks = 0

    def walk(block):
        nonlocal chunks
        for op in block.operations:
            name = op.operation.name
            if name.startswith("xllvm.intr.aie4.insert.staging."):
                chunk, index = op.operands
                index = IntegerAttr(index.owner.attributes["value"]).value
                assert index == chunks, f"expected chunk {chunks}, got {index}"
                got = evaluate(chunk, args, memo)
                (b,) = args.values()
                expected = [
                    t
                    for n in (2 * index, 2 * index + 1)
                    for t in sorted(
                        (t for t in b if t[2] == n), key=lambda t: (t[1], t[3])
                    )
                ]
                assert (
                    got == expected
                ), f"{func.attributes['sym_name']}: chunk {index} is not columns {2 * index}, {2 * index + 1}"
                chunks += 1
            elif name.startswith("xllvm.intr.aie4.staging.to.matrix."):
                assert chunks == 32, f"commit after {chunks} chunks, expected 32"
                chunks = 0
            for region in op.regions:
                for nested in region.blocks:
                    walk(nested)

    walk(body)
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
            for func in module.body.operations:
                check_func(func.operation)


if sys.argv[1] == "emit":
    emit()
else:
    check(sys.argv[2])
