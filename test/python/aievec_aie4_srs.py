# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# The srs helper builds aievec.aie4.srs with checked arguments. Without modes
# it reads the current crRnd and crSat; with them it overrides those
# registers around the op and restores them.

from aie.extras import types as T
from aie.helpers.dialects.func import func
from aie.helpers.dialects.aievec_aie4 import (
    CONV_EVEN,
    POS_INF,
    SAT,
    SYM_SAT,
    TRUNCATE,
    _override_modes,
    srs,
)
from aie.dialects.aievec import (
    AIE4ModeRegister,
    AIE4RoundingMode,
    AIE4SaturationMode,
)
from aie.ir import Module
from util import construct_and_print_module

# CHECK-LABEL: TEST: test_enum_strings
# CHECK: pos_inf 9
# CHECK: truncate 0
# CHECK: symmetric 3
# CHECK: crRnd 46
print("\nTEST: test_enum_strings")
assert str(AIE4RoundingMode.PosInf) == "pos_inf"
print(POS_INF, int(POS_INF))
print(TRUNCATE, int(TRUNCATE))
print(SYM_SAT, int(SYM_SAT))
print(AIE4ModeRegister.crRnd, int(AIE4ModeRegister.crRnd))
assert isinstance(SAT, AIE4SaturationMode)


# CHECK-LABEL: TEST: test_srs
# CHECK: %[[POS_INF:.*]] = arith.constant 9 : i32
# CHECK-NEXT: %[[SATURATE:.*]] = arith.constant 1 : i32
# CHECK-NEXT: %[[RND:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crRnd, %[[POS_INF]] : i32
# CHECK-NEXT: %[[SAT:.*]] = aievec.aie4.get_ctrl_reg crSat : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crSat, %[[SATURATE]] : i32
# CHECK-NEXT: aievec.aie4.srs %{{.*}} {isSigned = true, shift = 12 : i32} : vector<64xi32> -> vector<64xi8>
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crSat, %[[SAT]] : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crRnd, %[[RND]] : i32


# CHECK-NEXT: %[[RNE:.*]] = arith.constant 12 : i32
# CHECK-NEXT: %[[RND2:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crRnd, %[[RNE]] : i32
# CHECK-NEXT: aievec.aie4.srs %{{.*}} {isSigned = false, shift = 0 : i32} : vector<64xi32> -> vector<64xi8>
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crRnd, %[[RND2]] : i32
# CHECK-NEXT: aievec.aie4.srs %{{.*}} {isSigned = true, shift = 59 : i32} : vector<32xi32> -> vector<32xi16>
# CHECK-NEXT: return
# CHECK: ROUND TRIP OK
@construct_and_print_module
def test_srs(module):
    i32 = T.i32()

    @func(emit=True)
    def narrow(a: T.vector(64, i32), b: T.vector(32, i32)):
        srs(a, shift=12, signed=True, rounding=POS_INF, saturation=SAT)
        srs(a, shift=0, signed=False, rounding=CONV_EVEN)
        srs(b, shift=59, signed=True)

    assert module.operation.verify()
    print(module)
    assert str(Module.parse(str(module))) == str(module)
    print("ROUND TRIP OK")
    return None


# The override is restored even when building the op inside it fails.
# CHECK-LABEL: TEST: test_override_restores
# CHECK: %[[OLD:.*]] = aievec.aie4.get_ctrl_reg crFPOrder : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crFPOrder, %{{.*}} : i32
# CHECK-NEXT: aievec.aie4.set_ctrl_reg crFPOrder, %[[OLD]] : i32
@construct_and_print_module
def test_override_restores(module):
    @func(emit=True)
    def body():
        try:
            with _override_modes({AIE4ModeRegister.crFPOrder: 1}):
                raise RuntimeError("failed op")
        except RuntimeError:
            pass

    assert module.operation.verify()
    print(module)
    return None


# CHECK-LABEL: TEST: test_srs_errors
# CHECK: ValueError: srs: shift must be in [0, 59], got 60
# CHECK: TypeError: srs: shift must be an int in [0, 59], got True
# CHECK: ValueError: srs: acc must be vector<64xi32> or vector<32xi32>, got vector<16xi32>
# CHECK: TypeError: srs: signed must be a bool, got 1
# CHECK: TypeError: srs: rounding must be an AIE4RoundingMode or None, got 9
# CHECK: TypeError: srs: saturation must be an AIE4SaturationMode or None, got 1
@construct_and_print_module
def test_srs_errors(module):
    i32 = T.i32()

    @func(emit=True)
    def bad(a: T.vector(64, i32), c: T.vector(16, i32)):
        for kwargs in (
            dict(acc=a, shift=60, signed=True),
            dict(acc=a, shift=True, signed=True),
            dict(acc=c, shift=4, signed=True),
            dict(acc=a, shift=4, signed=1),
            dict(acc=a, shift=4, signed=True, rounding=9),
            dict(acc=a, shift=4, signed=True, saturation=1),
        ):
            acc = kwargs.pop("acc")
            try:
                srs(acc, **kwargs)
                print("no error")
            except (ValueError, TypeError) as e:
                print(f"{type(e).__name__}: {e}")

    return None
