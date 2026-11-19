# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checked builders for AIE4 matrix regions, MMACs, staging and commits.

Formats are INT8, UINT8, INT4, BF16 and FP8. UINT8 means INT8 with
rhs_signed=False. Plain integer slots become i32 constants.
"""

from ...dialects.aievec import (  # pyright: ignore[reportMissingImports]
    AIE4MatrixFormat,  # pyright: ignore[reportAttributeAccessIssue]
    AIE4MatrixRegionOp,  # pyright: ignore[reportAttributeAccessIssue]
    aie4_commit,  # pyright: ignore[reportAttributeAccessIssue]
    aie4_matrix_yield,  # pyright: ignore[reportAttributeAccessIssue]
    aie4_mmac,  # pyright: ignore[reportAttributeAccessIssue]
    aie4_mmac_active,  # pyright: ignore[reportAttributeAccessIssue]
    aie4_stage,  # pyright: ignore[reportAttributeAccessIssue]
)
from ...dialects.arith import (  # pyright: ignore[reportMissingImports]
    constant as _arith_constant,
)
from ...ir import (  # pyright: ignore[reportMissingImports]
    F32Type,
    InsertionPoint,
    IntegerType,
    Value,
    VectorType,
)

# ===----------------------------------------------------------------------=== #
# Matrix staging and MMAC
# ===----------------------------------------------------------------------=== #


class _Uint8:
    """INT8 with rhs_signed=False. A convenience, not a format enum."""

    def __repr__(self):
        return "UINT8"


INT8 = AIE4MatrixFormat.Int8
BF16 = AIE4MatrixFormat.Bf16
FP8 = AIE4MatrixFormat.Fp8
INT4 = AIE4MatrixFormat.Int4
UINT8 = _Uint8()

_INTEGER_FORMATS = (AIE4MatrixFormat.Int8, AIE4MatrixFormat.Int4)
_MMAC_COLUMNS = 64


def _format(fmt, rhs_signed, op):
    """Resolve UINT8 and check `fmt`. Returns (format enum, rhs_signed)."""
    if fmt is UINT8:
        if rhs_signed is True:
            raise ValueError(f"{op}: UINT8 implies rhs_signed=False")
        return AIE4MatrixFormat.Int8, False
    if not isinstance(fmt, AIE4MatrixFormat):
        raise TypeError(
            f"{op}: fmt must be INT8, UINT8, INT4, BF16 or FP8, got {fmt!r}"
        )
    return fmt, rhs_signed


def _signedness(fmt, name, value, op):
    """Integer formats require a bool; float formats reject the attribute."""
    if fmt in _INTEGER_FORMATS:
        if not isinstance(value, bool):
            raise ValueError(f"{op}: {fmt} requires {name}=True or False")
    elif value is not None:
        raise ValueError(f"{op}: {name} applies only to integer formats")
    return value


_SLOTS = range(32)


def _i32(v, name, op, valid, *, loc=None, ip=None):
    """Return `v` as an i32 constant if it is a plain int in `valid`.

    A Value passes through unchecked.
    """
    if isinstance(v, Value):
        return v
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"{op}: {name} must be an int or a Value, got {v!r}")
    if v not in valid:
        if isinstance(valid, range):
            expected = f"in [{valid.start}, {valid.stop})"
        else:
            expected = "one of " + ", ".join(str(x) for x in valid)
        raise ValueError(f"{op}: {name} must be {expected}, got {v}")
    return _arith_constant(IntegerType.get_signless(32), v, loc=loc, ip=ip)


def _acc_type(fmt):
    """vector<64xi32> for integer formats, vector<64xf32> for float ones."""
    if fmt in _INTEGER_FORMATS:
        element = IntegerType.get_signless(32)
    else:
        element = F32Type.get()
    return VectorType.get([_MMAC_COLUMNS], element)


def stage(fmt, chunk, slot, *, rhs_signed=None, loc=None, ip=None):
    """aievec.aie4.stage: write a 1024-bit chunk to staging slot `slot`."""
    fmt, rhs_signed = _format(fmt, rhs_signed, "stage")
    _signedness(fmt, "rhs_signed", rhs_signed, "stage")
    return aie4_stage(
        chunk,
        _i32(slot, "slot", "stage", _SLOTS, loc=loc, ip=ip),
        fmt,
        rhs_signed=rhs_signed,
        loc=loc,
        ip=ip,
    )


def commit(fmt, *, rhs_signed=None, loc=None, ip=None):
    """aievec.aie4.commit: copy the staging image to the active matrix."""
    fmt, rhs_signed = _format(fmt, rhs_signed, "commit")
    _signedness(fmt, "rhs_signed", rhs_signed, "commit")
    return aie4_commit(fmt, rhs_signed=rhs_signed, loc=loc, ip=ip)


def mmac(fmt, x, acc=None, *, lhs_signed=None, rhs_signed=None, loc=None, ip=None):
    """aievec.aie4.mmac: one row times the enclosing matrix_region's matrix.

    Without `acc` the accumulator is zero.
    """
    fmt, rhs_signed = _format(fmt, rhs_signed, "mmac")
    _signedness(fmt, "lhs_signed", lhs_signed, "mmac")
    _signedness(fmt, "rhs_signed", rhs_signed, "mmac")
    return aie4_mmac(
        _acc_type(fmt),
        x,
        fmt,
        acc=acc,
        lhs_signed=lhs_signed,
        rhs_signed=rhs_signed,
        loc=loc,
        ip=ip,
    )


def mmac_active(
    fmt, x, acc=None, *, lhs_signed=None, rhs_signed=None, loc=None, ip=None
):
    """aievec.aie4.mmac_active: one row times the committed matrix. Without
    `acc` the accumulator is zero."""
    fmt, rhs_signed = _format(fmt, rhs_signed, "mmac_active")
    _signedness(fmt, "lhs_signed", lhs_signed, "mmac_active")
    _signedness(fmt, "rhs_signed", rhs_signed, "mmac_active")
    return aie4_mmac_active(
        _acc_type(fmt),
        x,
        fmt,
        acc=acc,
        lhs_signed=lhs_signed,
        rhs_signed=rhs_signed,
        loc=loc,
        ip=ip,
    )


def matrix_region(b, inits, fmt, *, rhs_signed=None, results=None, loc=None, ip=None):
    """Build an aievec.aie4.matrix_region around the decorated body.

    The entry block takes the types of `inits`. The decorated function is
    called with the block arguments and returns the values to yield (a
    Value, a sequence of Values, or None). The result types are those of
    `inits` unless `results` lists them (e.g. a region without inits that
    yields a value). The decorator evaluates to the region's results: a
    Value for one result, a list for several, or the op for none.

        @matrix_region(b_tile, accs, INT8, rhs_signed=True)
        def out(*accs):
            return [mmac(INT8, rows[r], accs[r], lhs_signed=True,
                         rhs_signed=True) for r in range(len(accs))]
    """
    fmt, rhs_signed = _format(fmt, rhs_signed, "matrix_region")
    _signedness(fmt, "rhs_signed", rhs_signed, "matrix_region")
    inits = list(inits)

    def decorator(body):
        types = [v.type for v in inits]
        result_types = types if results is None else list(results)
        op = AIE4MatrixRegionOp(
            results_=result_types,
            rhs=b,
            inits=inits,
            format=fmt,
            rhs_signed=rhs_signed,
            loc=loc,
            ip=ip,
        )
        block = op.body.blocks.append(*types)
        with InsertionPoint(block):
            yielded = body(*block.arguments)
            if yielded is None:
                yielded = []
            elif isinstance(yielded, Value):
                yielded = [yielded]
            aie4_matrix_yield(list(yielded))
        values = op.results
        if len(values) == 1:
            return values[0]
        return list(values) if len(values) > 1 else op

    return decorator
