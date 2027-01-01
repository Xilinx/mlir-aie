//===- AIEVecOps.td - AIE vector op definitions -----------*- tablegen -*-====//
//
// Copyright (C) 2023-2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Defines AIE vector operations.
//===----------------------------------------------------------------------===//

#ifndef AIEVEC_OPS
#define AIEVEC_OPS

include "aie/Dialect/AIE/IR/AIEAttrs.td"
include "aie/Dialect/AIEVec/IR/AIEVecAttributes.td"
include "aie/Dialect/AIEVec/IR/AIEVecTypes.td"
include "aie/Dialect/AIEVec/IR/AIEVecTypeConstraints.td"

include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"

// Base class for AIE dialect ops.
class AIEVec_Op<string mnemonic, list<Trait> traits = []>
    : Op<AIEVec_Dialect, mnemonic, traits> {
  // For every AIE vector op, there needs to be a:
  //   * void ${C++ class of Op}::print(OpAsmPrinter &p)
  //   * LogicalResult ${C++ class of Op}::verify()
  //   * ParseResult ${C++ class of Op}::parse(OpAsmParser &parser,
  //                                         OperationState &result)
  // functions.
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def AIEVec_AddElemOp
    : AIEVec_Op<"add_elem", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector add elem";
  let description = [{
    AMD-specific AIE2 intrinsic that allows you to perform addition operation
    on all types of vectors.`$result = `$lhs + $rhs`.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

//===----------------------------------------------------------------------===//
// AIE4 elementwise multiply and multiply-accumulate
//===----------------------------------------------------------------------===//
//
// The float ops round by crVecRnd and update srFPVFlags. VMAC treats
// subnormal f32 and bf16 inputs, including the accumulator, as zero of the
// same sign, so subnormal * inf is NaN. A result that is still subnormal
// after rounding becomes zero of the same sign. `contract` does not authorize
// either, so the vector-to-aievec lowering creates these ops only with
// `aie4-flush-subnormals` and only from ops without an explicit rounding mode.

// Shared with XLLVM through AIE4CtrlRegResources.h.
def AIEVec_AIE4CRVecRndRes : Resource<"::xilinx::xllvm::AIE4CRVecRndResource">;
def AIEVec_AIE4FPVFlagsRes : Resource<"::xilinx::xllvm::AIE4FPVFlagsResource">;
defvar AIEVec_AIE4FloatMacEffects =
    MemoryEffects<[MemRead<AIEVec_AIE4CRVecRndRes>,
                   MemWrite<AIEVec_AIE4FPVFlagsRes>]>;

// Separate from `aievec.mul_elem`, whose types are AIE2 accumulator shapes.
def AIEVec_AIE4MulEwiseF32Op
    : AIEVec_Op<"aie4.mul_ewise_f32", [AllTypesMatch<["lhs", "rhs", "result"]>,
                                       AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 elementwise f32 vector multiply";
  let description = [{
    AIE4 elementwise multiply of two 1024-bit `vector<32xf32>` vectors:
    `$result = $lhs * $rhs`.

    AIE4's 1024-bit f32 accumulator has the shape of the input vector, so the
    product needs no UPS/SRS pair. Lowers to `vmul.f`.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

// Shares the MAC resource identity with XLLVM through AIE4CtrlRegResources.h.
def AIEVec_AIE4CRVecSatRes : Resource<"::xilinx::xllvm::AIE4CRVecSatResource">;

def AIEVec_AIE4MacEwiseI16I32Op
    : AIEVec_Op<"aie4.mac_ewise_i16_i32",
                [AllTypesMatch<["lhs", "rhs"]>,
                 AllTypesMatch<["acc", "result"]>,
                 MemoryEffects<[MemRead<AIEVec_AIE4CRVecSatRes>]>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$acc)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$result)> {
  let summary = "AIE4 elementwise integer multiply-accumulate";
  let description = [{
    Elementwise signed i16 x i16 multiply-accumulate. The multiplier widens
    each product to i32 and adds it to the corresponding accumulator lane.
    Inputs are `vector<32xi16>` (512 bits); the accumulator and result are
    `vector<32xi32>` (1024 bits).

    Lowers to `vmac`, which reads the vector saturation control `crVecSat`.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4MacEwiseF32Op
    : AIEVec_Op<
          "aie4.mac_ewise_f32", [AllTypesMatch<["lhs", "rhs", "acc", "result"]>,
                                 AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 elementwise f32 vector multiply-accumulate";
  let description = [{
    Computes `$acc + ($lhs * $rhs)` with one rounding, using fixed
    `vector<32xf32>` operands and result. Lowers to `vmac.f`.

    Fusing `arith.mulf` and `arith.addf` requires `contract` (or `fast`) on
    both operations, because it can change rounding. Otherwise the multiply
    lowers to `aievec.aie4.mul_ewise_f32` and the add stays separate.
  }];
  let assemblyFormat = "$lhs `,` $rhs `,` $acc attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4MscEwiseF32Op
    : AIEVec_Op<
          "aie4.msc_ewise_f32", [AllTypesMatch<["lhs", "rhs", "acc", "result"]>,
                                 AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 elementwise f32 vector multiply-subtract";
  let description = [{
    Computes `$acc - ($lhs * $rhs)` with one rounding, using fixed
    `vector<32xf32>` operands and result. Lowers to `vmsc.f`.

    Fusing `arith.mulf` and `arith.subf` requires `contract` (or `fast`) on
    both operations. Subtraction does not commute, so only a product on the
    right-hand side fuses: `%acc - %a * %b` is a multiply-subtract, while
    `%a * %b - %acc` is not.
  }];
  let assemblyFormat = "$lhs `,` $rhs `,` $acc attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4MulEwiseBf16F32Op
    : AIEVec_Op<"aie4.mul_ewise_bf16_f32", [AllTypesMatch<["lhs", "rhs"]>,
                                            AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 elementwise bf16 x bf16 -> f32 vector multiply";
  let description = [{
    Multiplies fixed `vector<32xbf16>` operands and rounds the product to
    `vector<32xf32>`. Lowers to `vmul.f` with no intermediate bf16 rounding.

    Replaces `extf` + `extf` + `mulf` without contraction permission:
    bf16-to-f32 widening is exact, and the product is still rounded to f32.
    Subnormal inputs and results flush to zero, as for the f32 ops.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4MacEwiseBf16F32Op
    : AIEVec_Op<"aie4.mac_ewise_bf16_f32", [AllTypesMatch<["lhs", "rhs"]>,
                                            AllTypesMatch<["acc", "result"]>,
                                            AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary =
      "AIE4 elementwise bf16 x bf16 -> f32 vector multiply-accumulate";
  let description = [{
    Computes `$acc + ($lhs * $rhs)` with one rounding. Inputs are fixed
    `vector<32xbf16>`; the accumulator and result are `vector<32xf32>`.
    Lowers to `vmac.f`.

    Fusing a widened bf16 product with `arith.addf` requires `contract` (or
    `fast`) on both the multiply and the add, as for `aie4.mac_ewise_f32`.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4MscEwiseBf16F32Op
    : AIEVec_Op<"aie4.msc_ewise_bf16_f32", [AllTypesMatch<["lhs", "rhs"]>,
                                            AllTypesMatch<["acc", "result"]>,
                                            AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 elementwise bf16 x bf16 -> f32 vector multiply-subtract";
  let description = [{
    Computes `$acc - ($lhs * $rhs)` with one rounding. Inputs are fixed
    `vector<32xbf16>`; the accumulator and result are `vector<32xf32>`.
    Lowers to `vmsc.f`.

    Fusing a widened bf16 product with `arith.subf` requires `contract` (or
    `fast`) on both the multiply and the subtract, and only fuses a product
    on the right-hand side, as for `aie4.msc_ewise_f32`.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 0;
}

//===----------------------------------------------------------------------===//
// AIE4 f32 add and subtract
//===----------------------------------------------------------------------===//

defvar AIEVec_AIE4F32OrV32F32 =
    AnyTypeOf<[F32, FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>;

class AIEVec_AIE4AddSubF32Op<string mnemonic, string operation, string symbol,
                             string arithOp, string scalarInstr,
                             string vectorInstr>
    : AIEVec_Op<mnemonic, [AllTypesMatch<["lhs", "rhs", "result"]>,
                           AIEVec_AIE4FloatMacEffects]>,
      Arguments<(ins AIEVec_AIE4F32OrV32F32:$lhs, AIEVec_AIE4F32OrV32F32:$rhs)>,
      Results<(outs AIEVec_AIE4F32OrV32F32:$result)> {
  let summary = "AIE4 f32 "#operation#", rounded by crVecRnd";
  let description = [{
    Computes `$lhs }]#symbol#[{ $rhs` on `f32` or `vector<32xf32>`, rounding by
    the current `crVecRnd`, and updates `srFPVFlags`. Like the native float
    multiply and MAC, it reads subnormal inputs as zero of the same sign, and
    a result that is still subnormal after rounding becomes zero of the same
    sign. Unlike `}]#arithOp#[{`, it declares the `crVecRnd` read, so an
    override around it sticks (see `aievec.aie4.set_ctrl_reg`). Lowers to
    `}]#scalarInstr#[{` or `}]#vectorInstr#[{`.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4AddF32Op
    : AIEVec_AIE4AddSubF32Op<"aie4.add_f32", "add", "+", "arith.addf", "add.f",
                             "vadd.f">;
def AIEVec_AIE4SubF32Op
    : AIEVec_AIE4AddSubF32Op<"aie4.sub_f32", "subtract", "-", "arith.subf",
                             "sub.f", "vsub.f">;

//===----------------------------------------------------------------------===//
// AIE4 SRS, UPS and conversions
//===----------------------------------------------------------------------===//

def AIEVec_AIE4CRRndRes : Resource<"::xilinx::xllvm::AIE4CRRndResource">;
def AIEVec_AIE4CRSatRes : Resource<"::xilinx::xllvm::AIE4CRSatResource">;
def AIEVec_AIE4SRSStatusRes
    : Resource<"::xilinx::xllvm::AIE4SRSStatusResource">;
def AIEVec_AIE4UPSStatusRes
    : Resource<"::xilinx::xllvm::AIE4UPSStatusResource">;
def AIEVec_AIE4F2FFlagsRes : Resource<"::xilinx::xllvm::AIE4F2FFlagsResource">;
def AIEVec_AIE4F2IFlagsRes : Resource<"::xilinx::xllvm::AIE4F2IFlagsResource">;
def AIEVec_AIE4StochasticStateRes
    : Resource<"::xilinx::xllvm::AIE4StochasticStateResource">;

def AIEVec_AIE4SRSI32I16Op
    : AIEVec_Op<"aie4.srs_i32_i16",
                [MemoryEffects<[MemRead<AIEVec_AIE4CRRndRes>,
                                MemRead<AIEVec_AIE4CRSatRes>,
                                MemWrite<AIEVec_AIE4SRSStatusRes>,
                                MemRead<AIEVec_AIE4StochasticStateRes>,
                                MemWrite<AIEVec_AIE4StochasticStateRes>]>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$source,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<31>]>:$shift,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$result)> {
  let summary = "AIE4 shift-round-saturate: i32 accumulator -> i16 vector";
  let description = [{
    Narrows a `vector<32xi32>` accumulator to `vector<32xi16>` with the AIE4
    SRS instruction. Each lane is shifted right by `$shift` (0..31), rounded
    by `crRnd`, then saturated or truncated by `crSat` into the signed
    (`$isSigned`, the default) or unsigned output range.

    The op writes the SRS overflow status and reads the current modes (see
    `aievec.aie4.set_ctrl_reg`), so no pattern fuses `arith.shrsi` and
    `arith.trunci` into it.

    Lowers to `llvm.aie4.I512.v32.acc32.srs`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4SRSOp
    : AIEVec_Op<"aie4.srs",
                [MemoryEffects<[MemRead<AIEVec_AIE4CRRndRes>,
                                MemRead<AIEVec_AIE4CRSatRes>,
                                MemWrite<AIEVec_AIE4SRSStatusRes>,
                                MemRead<AIEVec_AIE4StochasticStateRes>,
                                MemWrite<AIEVec_AIE4StochasticStateRes>]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$source,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<59>]>:$shift,
          BoolAttr:$isSigned)>,
      Results<(outs AnyTypeOf<
          [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>]>:$result)> {
  let summary = "AIE4 shift-round-saturate: i32 accumulator -> i8 or i16";
  let description = [{
    Narrows an i32 accumulator, `vector<64xi32>` to `vector<64xi8>` or
    `vector<32xi32>` to `vector<32xi16>`. Each lane is shifted right by
    `shift` (0..59), rounded by the current `crRnd`, then saturated or
    truncated by the current `crSat` into the signed (`isSigned`) or
    unsigned output range. The accumulator lanes are read as signed. To use
    other modes, override them around the op (see
    `aievec.aie4.set_ctrl_reg`).

    Lowers to `llvm.aie4.I512.v64.acc32.srs` or
    `llvm.aie4.I512.v32.acc32.srs`.

    Example:
    ```mlir
    %y = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true}
         : vector<64xi32> -> vector<64xi8>
    ```
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}

def AIEVec_AIE4UPSI16I32Op
    : AIEVec_Op<"aie4.ups_i16_i32",
                [MemoryEffects<[MemRead<AIEVec_AIE4CRSatRes>,
                                MemWrite<AIEVec_AIE4UPSStatusRes>]>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$source,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<31>]>:$shift,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$result)> {
  let summary = "AIE4 up-shift: i16 vector -> i32 accumulator";
  let description = [{
    Sign- or zero-extends `vector<32xi16>` to `vector<32xi32>`, then shifts
    left by `$shift`. Reads `crSat` and updates `srUPS_of`. It also reads
    `crUPSMode`, which the backend sets itself, and the selected
    `upsSign0`/`upsSign1` field, which the compiler assumes holds its ABI
    value.

    Widening with a zero shift is exact under the ABI signedness modes, and
    is used for `arith.extsi`/`arith.extui`. A nonzero shift can overflow;
    whether it wraps or saturates depends on the ambient modes. Lowers to
    `vups.2x` or the load-fused `vlda.ups.2x`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4UnpackI8I16Op
    : AIEVec_Op<"aie4.unpack_i8_i16", [Pure]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I8]>:$source,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$result)> {
  let summary = "AIE4 widen i8 vector -> i16 vector, exact";
  let description = [{
    Sign-extends `vector<32xi8>` to `vector<32xi16>` when `isSigned` is true
    (the default), and zero-extends otherwise. The result is exact.

    The instruction reads the selected `unpackSign0`/`unpackSign1` field of
    `crUnpackSign`, which the compiler assumes holds its ABI values
    (0 = unsigned, 1 = signed), and `crUnpackSize`, which the backend sets
    to 16-bit lanes itself. The op neither reads nor writes any other mode
    state. Lowers to `vunpack.2x` or the load-fused `vldb.unpack.2x`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4ConvBF16F32Op
    : AIEVec_Op<"aie4.conv_bf16_f32", [Pure]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$source)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$result)> {
  let summary = "AIE4 widen bf16 vector -> f32 accumulator, exact";
  let description = [{
    Exactly widens `vector<32xbf16>` to `vector<32xf32>` without reading or
    updating control registers. Lowers to `vconv.fp32.bf16` or the
    load-fused `vlda.conv.fp32.bf16`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

// The stochastic-state effect is conservative: stochastic rounding is not
// documented for f32 -> bf16.
def AIEVec_AIE4ConvF32BF16Op
    : AIEVec_Op<"aie4.conv_f32_bf16",
                [MemoryEffects<[MemRead<AIEVec_AIE4CRRndRes>,
                                MemWrite<AIEVec_AIE4F2FFlagsRes>,
                                MemRead<AIEVec_AIE4StochasticStateRes>,
                                MemWrite<AIEVec_AIE4StochasticStateRes>]>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$source)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$result)> {
  let summary = "AIE4 narrow f32 accumulator -> bf16 vector, ambient rounding";
  let description = [{
    Narrows `vector<32xf32>` to `vector<32xbf16>`, rounding by the current
    `crRnd`, and updates `srF2FFlags`. With `crRnd == 0`, rounding is toward
    negative infinity.

    Lowers to `vconv.bf16.fp32` or the store-fused `vst.conv.bf16.fp32`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4ConvF32I32Op
    : AIEVec_Op<"aie4.conv_f32_i32",
                [MemoryEffects<[MemRead<AIEVec_AIE4CRRndRes>,
                                MemRead<AIEVec_AIE4CRSatRes>,
                                MemWrite<AIEVec_AIE4F2IFlagsRes>,
                                MemRead<AIEVec_AIE4StochasticStateRes>,
                                MemWrite<AIEVec_AIE4StochasticStateRes>]>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$source,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$result)> {
  let summary = "AIE4 convert an f32 vector to an i32 vector";
  let description = [{
    Converts `vector<32xf32>` to `vector<32xi32>`. `$isSigned` selects the
    signed or unsigned form of the instruction.

    The discarded fraction is rounded by the current `crRnd`, so only an
    integral input converts the same in every mode. The instruction always
    saturates, and the signed form reads `crSat` bit 1 to choose the
    symmetric bound, which clips the in-range -2^31.

    Lowers to `llvm.aie4.v32float.to.v32int32`, one instruction for 32 lanes.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

//===----------------------------------------------------------------------===//
// AIE4 mode registers
//===----------------------------------------------------------------------===//

def AIEVec_AIE4GetCtrlRegOp
    : AIEVec_Op<"aie4.get_ctrl_reg", [DeclareOpInterfaceMethods<
                                         MemoryEffectsOpInterface>]>,
      Arguments<(ins AIEVec_AIE4ModeRegisterAttr:$reg)>,
      Results<(outs I32:$result)> {
  let summary = "AIE4 read a rounding, saturation or float mode register";
  let description = [{
    Returns the current value of the mode register `reg`, for example to
    restore it after an override (see `aievec.aie4.set_ctrl_reg`). Reads
    only that register. Lowers to `llvm.aie4.get.ctrl.reg`.
  }];
  let assemblyFormat = "$reg attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4SetCtrlRegOp
    : AIEVec_Op<"aie4.set_ctrl_reg", [DeclareOpInterfaceMethods<
                                         MemoryEffectsOpInterface>]>,
      Arguments<(ins AIEVec_AIE4ModeRegisterAttr:$reg, I32:$value)> {
  let summary = "AIE4 write a rounding, saturation or float mode register";
  let description = [{
    Writes `value` only to the selected mode register `reg`.
    Lowers to `llvm.aie4.set.ctrl.reg`.

    Each core initializes its modes once at entry (see `aie.core`). A
    callee that changes a mode leaves it changed on return unless it
    restores the previous value. To override a mode temporarily, save
    its value and restore it after the last operation that needs it.

    ```mlir
    %old = aievec.aie4.get_ctrl_reg crRnd : i32
    %pos_inf = arith.constant 9 : i32
    aievec.aie4.set_ctrl_reg crRnd, %pos_inf : i32
    %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true}
         : vector<64xi32> -> vector<64xi8>
    aievec.aie4.set_ctrl_reg crRnd, %old : i32
    ```

    AIEVec operations such as `aievec.aie4.add_f32`, `aievec.aie4.sub_f32`
    and `aievec.aie4.conv_f32_bf16` declare which registers they read.
    Use them when an operation must stay inside an override. MLIR can
    move or fold pure `arith` operations before `convert-aievec-to-llvm`.

    For the following operations with an explicit rounding mode,
    `convert-aievec-to-llvm` saves the register, sets the requested mode
    for the intrinsic and restores the previous value.

    * `crRnd` controls `arith.truncf` from `f32` to `bf16` or `f16` and
      from `vector<32xf32>` to `vector<32xbf16>`.
    * `crVecRnd` controls `arith.addf` and `arith.subf` on `f32` or
      `vector<32xf32>` when `aie4-flush-subnormals` is enabled. Otherwise
      these operations retain their explicit mode in `arith`.

    Both registers encode `downward` as 0, `upward` as 1, `toward_zero`
    as 2, `to_nearest_away` as 11 and `to_nearest_even` as 12.
  }];
  let assemblyFormat = "$reg `,` $value attr-dict `:` type($value)";
  let hasVerifier = 0;
}

//===----------------------------------------------------------------------===//
// AIE4 min/max/compare/select
//===----------------------------------------------------------------------===//
//
// Integer min/max/compare rely on the ABI keeping crVaddSign fields 0 and 1
// at their reset values (unsigned, signed); no other mode is read.
// vector<128xi8> is unsupported: its mask exceeds 64 bits.
def AIEVec_AIE4MinMaxOp
    : AIEVec_Op<"aie4.minmax", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$lhs,
          AnyTypeOf<[FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$rhs,
          AIEVec_AIE4MinMaxKindAttr:$kind,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(outs AnyTypeOf<
          [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
           FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
           FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$result)> {
  let summary = "AIE4 native signed/unsigned vector min/max";
  let description = [{
    Computes per-lane minimum or maximum, selected by `$kind`, with signed
    or unsigned comparison selected by `$isSigned`. Lowers to `vmin_ge` or
    `vmax_lt`.
  }];
  let assemblyFormat = "$lhs `,` $rhs `` `[` `kind` `=` $kind `,` `signed` `=` "
                       "$isSigned `]` attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4CmpOp
    : AIEVec_Op<"aie4.cmp", [Pure, AllTypesMatch<["lhs", "rhs"]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$lhs,
          AnyTypeOf<[FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$rhs,
          AIEVec_AIE4CmpPredicateAttr:$predicate,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(outs AnyUnsignedInteger:$result)> {
  let summary = "AIE4 native vector compare, mask result";
  let description = [{
    Compares each lane using `lhs < rhs` (`lt`) or `lhs >= rhs` (`ge`),
    with signedness selected by `$isSigned`. Greater-than and less-or-equal
    comparisons use swapped operands. Equality predicates use generic lowering.

    Result bit i contains the comparison for lane i. The mask type is `ui64`
    for `vector<64xi8>` and `vector<64xi16>`, and `ui32` for `vector<32xi16>`,
    `vector<16xi32>`, and `vector<32xi32>`. For `vector<16xi32>`, only the low
    16 mask bits correspond to lanes. LLVM lowering represents 64-bit masks
    as `vector<2xi32>` register pairs.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs `` `[` `pred` `=` $predicate `,` `signed` `=` $isSigned "
      "`]` attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 1;
}

def AIEVec_AIE4SelOp
    : AIEVec_Op<"aie4.sel", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
               FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$lhs,
          AnyTypeOf<[FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$rhs,
          AnyUnsignedInteger:$sel)>,
      Results<(outs AnyTypeOf<
          [FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>,
           FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
           FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>]>:$result)> {
  let summary = "AIE4 native lane-wise select with a packed mask";
  let description = [{
    Selects `$rhs[i]` when bit i of `$sel` is set, and `$lhs[i]` otherwise.
    The mask type follows the same vector-shape rules as `aievec.aie4.cmp`;
    bits above the lane count are ignored. Lowers to `vsel`.
  }];
  let assemblyFormat = "$lhs `,` $rhs `,` $sel attr-dict `:` type($lhs) `,` "
                       "type($sel) `,` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AIE4 float min/max/compare
//===----------------------------------------------------------------------===//
//
// Native operations read ambient crFPOrder. Source IEEE arithmetic compares
// integer encodings to remain independent of the mode.
def AIEVec_AIE4CRFPOrderRes
    : Resource<"::xilinx::xllvm::AIE4CRFPOrderResource">;

def AIEVec_AIE4FMinMaxOp
    : AIEVec_Op<
          "aie4.fminmax", [MemoryEffects<[MemRead<AIEVec_AIE4CRFPOrderRes>]>,
                           AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
               FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$lhs,
          AnyTypeOf<[FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$rhs,
          AIEVec_AIE4MinMaxKindAttr:$kind)>,
      Results<(outs AnyTypeOf<
          [FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>,
           FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>,
           FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
           FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$result)> {
  let summary = "AIE4 native float vector min/max using ambient crFPOrder";
  let description = [{
    Computes per-lane native minimum or maximum. At `crFPOrder = 0`, NaNs
    propagate and -0 orders before +0. Other modes use the hardware ordering
    selected by the ambient register. This operation does not change the mode.
  }];
  let assemblyFormat =
      "$lhs `,` $rhs `` `[` `kind` `=` $kind `]` attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4FCmpOp
    : AIEVec_Op<"aie4.fcmp", [MemoryEffects<[MemRead<AIEVec_AIE4CRFPOrderRes>]>,
                              AllTypesMatch<["lhs", "rhs"]>]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>,
               FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
               FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$lhs,
          AnyTypeOf<[FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>,
                     FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$rhs,
          AIEVec_AIE4CmpPredicateAttr:$predicate)>,
      Results<(outs AnyUnsignedInteger:$result)> {
  let summary = "AIE4 native float vector compare using ambient crFPOrder";
  let description = [{
    Computes per-lane native `lhs < rhs` (`lt`) or `lhs >= rhs` (`ge`). At
    `crFPOrder = 0`, both predicates are false for NaN operands, and signed
    zeros compare equal. Other modes use the hardware ordering selected by
    the ambient register. This operation does not change the mode.

    The unsigned result packs lane i into bit i: ui32 for 16 or 32 lanes,
    ui64 for 64 lanes. Only the low 16 bits are meaningful for 16 lanes.
  }];
  let assemblyFormat = "$lhs `,` $rhs `` `[` `pred` `=` $predicate `]` "
                       "attr-dict `:` type($lhs) `,` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AIE4 1024-bit vector reductions
//===----------------------------------------------------------------------===//
def AIEVec_AIE4ReduceOp
    : AIEVec_Op<"aie4.reduce", [Pure]>,
      Arguments<(
          ins AnyTypeOf<
              [FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>,
               FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>]>:$source,
          Optional<AnyTypeOf<[I32, F32]>>:$seed,
          AIEVec_AIE4ReduceKindAttr:$kind)>,
      Results<(outs AnyTypeOf<[I32, F32]>:$result)> {
  let summary = "AIE4 native 1024-bit vector reduction (vminr/vmaxr/vaddr[.f])";
  let description = [{
    Reduces a fixed 32-lane i32 or f32 vector. An optional scalar seed
    participates as an additional value; its type and the result type match
    the vector element type. Integer min/max are signed, and floating min/max
    propagate NaNs.

    Native integer `add` saturates at the i32 limits; standard
    `vector.reduction<add>` wraps. Native f32 `add` accumulates in a wider
    adder and rounds once, so it may differ from an ordered f32 reduction.
  }];
  let assemblyFormat = "$kind $source (`,` $seed^)? attr-dict `:` "
                       "type($source) (`,` type($seed)^)? `->` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AIE4 shuffle
//===----------------------------------------------------------------------===//
//
// VSHUFFLE takes 512-bit operands. Two-operand modes transpose their
// logical 1024-bit concatenation and return one 512-bit half.
def AIEVec_AIE4ShuffleVector
    : AllOfType<
          [FixedVectorOfRank<[1]>,
           VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16, F32]>],
          "fixed one-dimensional 512-bit vector of i8, i16, i32, bf16 or f32">;

def AIEVec_AIE4ShuffleOp
    : AIEVec_Op<
          "aie4.shuffle", [Pure, AllTypesMatch<["lhs", "result"]>,
                           OptionalTypesMatchWith<
                               "result and rhs have the same type", "result",
                               "rhs", "::llvm::cast<Type>($_self)">]>,
      Arguments<(ins AIEVec_AIE4ShuffleVector:$lhs,
          Optional<AIEVec_AIE4ShuffleVector>:$rhs,
          AIEVec_AIE4ShuffleModeAttr:$mode)>,
      Results<(outs AIEVec_AIE4ShuffleVector:$result)> {
  let summary = "AIE4 512-bit vector shuffle/transpose (vshuffle)";
  let description = [{
    Shuffles fixed, one-dimensional 512-bit vectors using `llvm.aie4.vshuffle`.

    `t32_4x4` and `t8_8x8` transpose a row-major square matrix in `lhs`
    and forbid `rhs`. `t<w>_2x<n>_lo` and `t<w>_2x<n>_hi` require `rhs` and
    interleave the lower or upper n/2 lanes of `lhs` and `rhs`, with `lhs`
    supplying the even lanes: `t32_2x16_lo` gives lanes 0-7 of each.
    All operands and the result must have the same type, and the element
    width must match the mode's `T<w>_` prefix.
  }];
  let assemblyFormat = "$lhs (`,` $rhs^)? `` `[` `mode` `=` $mode `]` "
                       "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AIE4 approximate transcendentals and reciprocal
//===----------------------------------------------------------------------===//
//
// Vector-to-AIEVec creates these ops only from source ops carrying
// fastmath<afn>.

def AIEVec_AIE4BiasedExp2Op
    : AIEVec_Op<"aie4.biased_exp2", [Pure]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$source)>,
      Results<(outs AnyTypeOf<
          [FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>,
           FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>]>:$result)> {
  let summary = "AIE4 approximate biased base-2 exponential (vexp2)";
  let description = [{
    Approximates `2^t` per lane, where `t = floor((x - 895) * 2^11) / 2^11`:
    the instruction subtracts 895 and keeps 11 fractional bits. To compute
    `2^x`, add a bias first. 895 + 2^-12 turns the floor into rounding to the
    nearest grid point. Vector-to-AIEVec uses it for an f32 result, and an
    empirical 895 + 2^-10 for a bf16 result.

    The bias add is an f32 vector add, which rounds as `crVecRnd` selects;
    the bias assumes round-to-nearest-even (`crVecRnd` = 12).

    The result type selects the instruction form:
    - `vector<32xbf16>`: VEXP2.bf16 (`llvm.aie4.exp2`), error below 1 bf16
      ULP.
    - `vector<32xf32>`: VEXP2.fp32 (`llvm.aie4.exp2.bf20`), an f32 with the
      11 least significant bits cleared, error at most 1 fp16 ULP.

    A NaN input produces a fixed NaN. `t >= 128` produces +Inf;
    `t <= -134` (bf16) or `t < -138` (f32) produces 0.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4TanhOp
    : AIEVec_Op<"aie4.tanh", [Pure]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$source)>,
      Results<(
          outs FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$result)> {
  let summary = "AIE4 approximate hyperbolic tangent (vtanh)";
  let description = [{
    Truncates each f32 lane to bf16, then approximates `tanh` with relative
    error below 8.3%, measured after the truncation. +/-Inf map to +/-1. A
    NaN maps to 0x7F81 for a positive-sign input and 0xFF81 for a
    negative-sign input. Lowers to `llvm.aie4.tanh`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($source) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_AIE4InvOp : AIEVec_Op<"aie4.inv", []>,
                       Arguments<(ins F32:$source)>,
                       Results<(outs F32:$result)> {
  let summary = "AIE4 approximate scalar f32 reciprocal (inv)";
  let description = [{
    Approximates `1.0 / x` with the scalar INV instruction. For normal inputs
    and results, the error is at most 1 ULP. Denormal inputs are read as zero
    and denormal results are flushed to zero. The instruction writes the
    srFPNlf status flags, so the op has unknown side effects. Lowers to
    `llvm.aie4.inv`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_SubElemOp
    : AIEVec_Op<"sub_elem", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector sub elem";
  let description = [{
    AMD-specific AIE2 intrinsic that allows you to perform substraction operation
    on all types of vectors.`$result = `$lhs - $rhs`.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_FMAElemOp
    : AIEVec_Op<"mac_elem", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          AnyVectorOfNonZeroRank:$acc,
          DefaultValuedAttr<BoolAttr, "false">:$fmsub)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 element-wise vector fused multiply-add";
  let description = [{
    AMD-specific multiply-add operation. It multiplies two 1-D vectors in the same channel,
    and adds the result to an accumulator.
    `$result = `$lhs * $rhs + $acc`.
    Note: the same operator can be used as fmsub operator by setting the
    'fmsub' bool to true.
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$lhs, "mlir::Value":$rhs, "mlir::Value":$acc,
          "bool":$fmsub),
      [{build($_builder, $_state, acc.getType(), lhs, rhs, acc,
            fmsub);}]>];
  let extraClassDeclaration = [{
    // Get the attribute names
    llvm::StringRef getSubAttrName() { return "fmsub"; }
  }];
}

def AIEVec_MulElemOp
    : AIEVec_Op<"mul_elem", [Pure, SameTypeOperands, SameOperandsShape,
                             SameOperandsAndResultShape,
                             isOperandResultTypePairValidForAIE2MulElem<
                                 "lhs", "rhs", "result">]>,
      Arguments<(ins VectorOfLengthAndType<[16, 32, 64], [I8, I16, I32, BF16,
                                                          F32]>:$lhs,
          VectorOfLengthAndType<[16, 32, 64], [I8, I16, I32, BF16, F32]>:$rhs)>,
      Results<(
          outs VectorOfLengthAndType<[16, 32, 64], [I32, I64, F32]>:$result)> {
  let summary = "AIE2 vector element-wise multiply";
  let description = [{
    AMD-specific multiply operation that multiplies two 1-D vectors in the same channel.
    The vector sizes are at least 512 bits.
    `$result = `$lhs * $rhs`.
    Currently, the following are the supported type combinations:
        lhs                | rhs                | Accumulator
      :------------------:|:------------------:|:-----------------:
        `vector<32xi8>`    | `vector<32xi8>`    | `vector<32xi32>`
        `vector<32xi16>`   | `vector<32xi16>`   | `vector<32xi32>`
        `vector<32xbf16>`  | `vector<32xbf16>`  | `vector<32xf32>` (AIE2P)
        `vector<64xbf16>`  | `vector<64xbf16>`  | `vector<64xf32>` (AIE2P)
        `vector<16xi32>`   | `vector<16xi32>`   | `vector<16xi64>`
        `vector<16xbf16>`  | `vector<16xbf16>`  | `vector<16xf32>`
        `vector<16xf32>`   | `vector<16xf32>`   | `vector<16xf32>`'
  }];
}

def AIEVec_BroadcastOp
    : AIEVec_Op<"broadcast", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source,
          DefaultValuedAttr<ConfinedAttr<AIEI8Attr, [IntNonNegative]>,
                            "0">:$idx)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 broadcast";
  let description = [{
    AMD-specific broadcast intrinsic. Extract element index from vector and broadcasts its
    value to all lanes of the vector.
    `$result = broadcast($source, $idx)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$source, "int32_t":$idx),
      [{build($_builder, $_state, source.getType(), source, idx);}]>];
}

def AIEVec_BroadcastScalarOp
    : AIEVec_Op<"broadcast_scalar", [Pure]>,
      Arguments<(ins AnyTypeOf<[BF16, F32, I32, I16, I8]>:$source)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 broadcast scalar";
  let description = [{
    AMD-specific broadcast scalar intrinsic. Broadcasts input value to all vector lanes.
    `$result = broadcast_scalar($source)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$source),
      [{build($_builder, $_state, source.getType(), source);}]>];
}

def AIEVec_UPSOp
    : AIEVec_Op<"ups", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source,
          DefaultValuedAttr<ConfinedAttr<AIEI8Attr, [IntNonNegative]>,
                            "0">:$shift,
          DefaultValuedAttr<
                     ConfinedAttr<AIEI32Attr, [IntMinValue<0>, IntMaxValue<1>]>,
                     "1">:$sign)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE ups";
  let description = [{
    AMD-specific upshift intrinsic. Moves data from AIE vector data type
    to accumulator data type. The adjustment in precision is controlled by
    the shift parameter. The sign parameter controls whether integer sources
    are sign (1) or zero (0) extended.
    `$result = ups($source, $shift, $sign)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$source, "int8_t":$shift),
      [{build($_builder, $_state, source.getType(), source, shift, 1);}]>];
  let hasFolder = 1;
}

def AIEVec_CastOp : AIEVec_Op<"cast", [Pure]>,
                    Arguments<(ins AnyVectorOfNonZeroRank:$source,
                        DefaultValuedAttr<BoolAttr, "false">:$isResAcc)>,
                    Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE cast";
  let description = [{
    AIE2 cast intrinsic. Cast values from source data type to result data types.
    `$result = cast($source, isResAcc)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$source, "bool":$isResAcc),
      [{build($_builder, $_state, source.getType(), source, isResAcc);}]>];
  let hasFolder = 1;
}

def AIEVec_SRSOp
    : AIEVec_Op<"srs", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source, AnyInteger:$shift,
          DefaultValuedAttr<
                     ConfinedAttr<AIEI32Attr, [IntMinValue<0>, IntMaxValue<1>]>,
                     "1">:$sign,
          OptionalAttr<Arith_RoundingModeAttr>:$roundingmode,
          UnitAttr:$saturate)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE srs";
  let description = [{
    AMD-specific shift-round-saturate intrinsic. Moves values from
    accumulator data type to AIE vector data types. The adjustment in
    precision is controlled by the shift parameter. The sign parameter
    controls signed (1) vs unsigned (0) saturation.
    `$result = srs($source, $shift, $sign)`

    The optional `roundingmode` is the rounding the op it was lowered from
    asks for (the `roundingmode` of an arith op). The core's rounding mode is
    set from it; without it, the compiler chooses.

    Whether values out of the result's range saturate or wrap around depends
    on the core's saturation mode. `saturate` marks an op whose result is only
    correct with saturation on, such as one that absorbed a clamp to the
    result's range; the core then turns saturation on.
  }];
  let builders = [OpBuilder<(ins "::mlir::Type":$result,
                                "::mlir::Value":$source, "::mlir::Value":$shift,
                                CArg<"uint32_t", "1">:$sign),
                            [{
      build($_builder, $_state, result, source, shift, sign,
            ::mlir::arith::RoundingModeAttr{}, /*saturate=*/false);
    }]>];
  let hasFolder = 1;
}

def AIEVec_UPDOp
    : AIEVec_Op<"upd", [Pure, AttrSizedOperandSegments]>,
      Arguments<(ins AnyShaped:$source, Variadic<Index>:$indices,
          DefaultValuedAttr<AIEI32Attr, "0">:$offset,
          DefaultValuedAttr<
                     ConfinedAttr<AIEI8Attr, [IntMinValue<0>, IntMaxValue<1>]>,
                     "0">:$index,
          Optional<AnyVectorOfNonZeroRank>:$vector)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE upd";
  let description = [{
    AMD-specific update intrinsic. General upd intrinsic updates contiguous
    lanes of the result vector from a smaller source vector. This form of
    upd intrinsic combines the load of data from memory into a vector
    register, and then updating the lanes of the result vector using it.
    `$result = upd($source[$indices], $offset, $index)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Type":$resultType, "mlir::Value":$source,
          "mlir::ValueRange":$indices, "int32_t":$offset, "int8_t":$index),
      [{build($_builder, $_state, resultType, source, indices,
                   offset, index, nullptr);}]>];
}

def AIEVec_ConcatOp
    : AIEVec_Op<"concat", [Pure, InferTypeOpAdaptor, ]>,
      Arguments<(ins Variadic<AnyVectorOfNonZeroRank>:$sources)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE concat";
  let description = [{
    AMD-specific concat intrinsic. Concatenates two or more smaller
    vectors into a bigger vector. The verifier confirms that all the
    input vectors have the same number of lanes.
    `$result = concat($sources[0], $sources[1], ...)`
  }];
}

def AIEVec_ExtOp : AIEVec_Op<"ext", [Pure]>,
                   Arguments<(ins AnyVectorOfNonZeroRank:$source,
                       ConfinedAttr<AIEI8Attr, [IntNonNegative]>:$index)>,
                   Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE ext";
  let description = [{
    AMD-specific vector extract intrinsic. Selects contiguous lanes from
    the source vector, and transfers the data from those lanes to the
    result. The source divides into equal parts as wide as the result, and
    index selects one of them: index 0 extracts the lowest part, index 1 the
    next one, and so on. The verifier requires index to be less than the
    number of parts.
    `$result = ext($source, $index)`
  }];
}

def AIEVec_PackOp : AIEVec_Op<"pack", [Pure]>,
                    Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
                    Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE pack";
  let description = [{
    AMD-specific pack intrinsic. Pack a vector of 16-bit values into
    a vector of 8-bit values.
    `$result = pack($source)`
  }];
}

def AIEVec_UnpackOp : AIEVec_Op<"unpack", [Pure]>,
                      Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
                      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE unpack";
  let description = [{
    AMD-specific unpack intrinsic. Unpack a vector of 8-bit values into
    a vector of 16-bit values.
    `$result = unpack($source)`
  }];
}

def AIEVec_ShiftOp
    : AIEVec_Op<"shift", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          I32:$shift, DefaultValuedAttr<BoolAttr, "false">:$isAcc)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 concat and shift";
  let description = [{
    AMD-specific shift intrinsic. Concatenates two
    vectors into a bigger vector, interprets them as a vector of 128 bytes
    and returns v1::v2[shift: shift+64]. `shift` is the number of bytes to
    be shifted. The verifier confirms that all the input and result vectors
    have the same number of lanes and element types.
    `$result = shift($lhs, $rhs, $shift)`
  }];
}

def AIEVec_LegacyShuffleOp : AIEVec_Op<"legacyshuffle", [Pure]>,
                             Arguments<(ins AnyVectorOfNonZeroRank:$source,
                                 DefaultValuedAttr<AIEI32Attr, "0">:$mode)>,
                             Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 shuffle";
  let description = [{
    AMD-specific vector shuffle intrinsic by a specific shuffle mode.
    `$result = shuffle($source, $mode)`
  }];
}

def AIEVec_MulConvOp
    : AIEVec_Op<"mul_conv", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          DefaultValuedAttr<AIEI32Attr, "0">:$M,
          DefaultValuedAttr<AIEI32Attr, "0">:$N)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 multiply convolution";
  let description = [{
    AMD-specific multiply convolution intrinsic. Multiply convolution operation
    of (M x N)matrix with (N x 1)kernel.
    `$result = mul_convMxN($lhs, $rhs)`
  }];
  let builders = [OpBuilder<
      (ins "mlir::Value":$lhs, "mlir::Value":$rhs, "mlir::Type":$accType,
          "int32_t":$M, "int32_t":$N),
      [{build($_builder, $_state, accType, lhs, rhs, M, N);}]>];
}

def AIEVec_FMAConvOp
    : AIEVec_Op<"fma_conv", [Pure]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          AnyVectorOfNonZeroRank:$acc, DefaultValuedAttr<AIEI32Attr, "0">:$M,
          DefaultValuedAttr<AIEI32Attr, "0">:$N,
          DefaultValuedAttr<BoolAttr, "false">:$fmsub)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 multiply accumulate convolution";
  let description = [{
    AMD-specific multiply accumulate convolution intrinsic. Multiply accumulate convolution
    operation of (M x N)matrix with (N x 1)kernel.
    `$result = mac_convMxN($lhs, $rhs, $acc)`
  }];

  let extraClassDeclaration = [{
     // Get the attributes name
     llvm::StringRef getSubAttrName() { return "fmsub"; }
   }];
}

def AIEVec_MinOp
    : AIEVec_Op<"min", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector minimum";
  let description = [{
    AMD-specific intrinsic that calculates the minimum between two input vectors.
    `$result = min(`$lhs, $rhs`). Integer lanes compare as signed unless
    `$isSigned` is false.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_MaxOp
    : AIEVec_Op<"max", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          DefaultValuedAttr<BoolAttr, "true">:$isSigned)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector maximum";
  let description = [{
    AMD-specific intrinsic that calculates the maximum between two input vectors.
    `$result = max(`$lhs, $rhs`). Integer lanes compare as signed unless
    `$isSigned` is false.
  }];
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_CmpOp
    : AIEVec_Op<"cmp", [Pure, AllTypesMatch<["lhs", "rhs"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          DefaultValuedStrAttr<StrAttr, "">:$pred)>,
      Results<(outs AnyUnsignedInteger:$result)> {
  let summary = "AIE vector comparison";
  let description = [{
    AMD-specific intrinsic that performs element-wise comparisonof two input vectors.
    The attribute predicate defines which type of comparison is
    performed. The following comparisons are supported:

    -   equal (mnemonic: `"eq"`)
    -   not equal (mnemonic: `"ne"`)
    -   signed less than (mnemonic: `"slt"`)
    -   unsigned less than (mnemonic: `"ult"`)
    -   signed less than or equal (mnemonic: `"sle"`)
    -   unsigned less than or equal (mnemonic: `"ule"`)
    -   signed greater than (mnemonic: `"sgt"`)
    -   unsigned greater than (mnemonic: `"ugt"`)
    -   signed greater than or equal (mnemonic: `"sge"`)
    -   unsigned greater than or equal (mnemonic: `"uge"`)
  }];

  let assemblyFormat = "$lhs `,` $rhs ` ` `{` `pred` `=` $pred attr-dict `}` "
                       "`:` type($lhs) `,` type($rhs)  `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_SelOp
    : AIEVec_Op<"sel", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$lhs, AnyVectorOfNonZeroRank:$rhs,
          AnyUnsignedInteger:$sel)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector lane wise selection";
  let description = [{
    AMD-specific intrinsic that performs lane wise selection between two input vectors, if a bit of sel is zero, the lane of vector lhs is selected, else the lane of vector rhs is selected.
    `$result = sel(`$lhs, $rhs, $sel`).
  }];
  let assemblyFormat = "$lhs `,` $rhs `,` $sel attr-dict `:` type($lhs) `,` "
                       "type($rhs) `,` type($sel) `,` type($result)";
  let hasVerifier = 0;
}

def AIEVec_ExtElemOp
    : AIEVec_Op<"ext_elem", [Pure, AllElementTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source, I32:$index)>,
      Results<(outs AnyTypeOf<[BF16, F32, I32, I16, I8]>:$result)> {
  let summary = "AIE extract element";
  let description = [{AMD - specific extract element
                  intrinsic. Extract element determined by index from vector.
    `$result = ext_elem($source, $index)`.}];
  let assemblyFormat = "$source `,` $index attr-dict `:` type($source) `,` "
                       "type($index) `,` type($result)";
  let hasVerifier = 1;
}

def AIEVec_NegOp
    : AIEVec_Op<"neg", [Pure, AllTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector negative";
  let description = [{
    AMD-specific intrinsic that negates the vector and returns the result.
    `$result = neg(`$source`).
  }];
  let assemblyFormat = "$source attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_ExpOp
    : AIEVec_Op<"exp", [Pure, AllTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector exponential";
  let description = [{
    AMD-specific intrinsic that computes the exponential of the input vector.
    For AIE2P, this will be lowered to the exp2 intrinsic using the identity
    exp(x) = exp2(x * log2(e)).
    `$result = exp(`$source`).
  }];
  let assemblyFormat = "$source attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_TanhOp : AIEVec_Op<"tanh", [Pure]>,
                    Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
                    Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector hyperbolic tangent";
  let description = [{
    AMD-specific intrinsic that computes the hyperbolic tangent of the input
    vector. For AIE2P, this is lowered to the hardware tanh intrinsic.
    `$result = tanh(`$source`).
    The result has the shape of the source and its element type, or bf16
    lanes from f32 ones, which the intrinsic yields without widening them
    again.
  }];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def AIEVec_Exp2Op : AIEVec_Op<"exp2", [Pure]>,
                    Arguments<(ins AnyVectorOfNonZeroRank:$source)>,
                    Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE vector base-2 exponential";
  let description = [{
    AMD-specific intrinsic that computes 2 raised to each element of the input
    vector. For AIE2P, this is lowered to the hardware exp2 intrinsic.
    `$result = exp2(`$source`).
    The result has the shape of the source and its element type, or bf16
    lanes from f32 ones, which the intrinsic yields without widening them
    again.
  }];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def AIEVec_LinearApproxOp
    : AIEVec_Op<"linear_approx">,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$source,
          Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$lut_ab,
          Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$lut_cd,
          I32Attr:$step_bits, I32Attr:$bias)>,
      Results<(outs VectorOfLengthAndType<[16], [F32]>:$result)> {
  let summary = "AIE2P piecewise-linear approximation from a lookup table";
  let description = [{
    AMD AIEv2P-specific piecewise-linear approximation, the computation of
    `aie::linear_approx<bfloat16, aie::lut<4, float, bfloat16>>`. The input
    range is cut into segments of `2^step_bits`; segment `s` holds an f32
    offset and a bf16 slope, and each lane yields `offset + slope * x` for
    the segment its `x` falls in. Segment indices are biased by `bias` (the
    segment of `x = 0`) and clamped to the table.

    The table is `lut_ab` and `lut_cd`, the two copies `aie::lut` takes, each
    four f32 words per segment in `aie::lut<4>`'s parallel-lookup layout,
    so a table of `n` words has `n / 4` segments. The lookup reads both at
    once: they must be aligned to a vector register and in different memory
    banks (aiecc --check-lut-banks verifies the latter).
  }];
  let assemblyFormat = [{$source `,` $lut_ab `,` $lut_cd attr-dict `:`
                         type($source) `,` type($lut_ab) `,` type($lut_cd)
                         `->` type($result)}];
  let hasVerifier = 1;
}

def AIEVec_ParallelLookupOp
    : AIEVec_Op<"parallel_lookup">,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16, I16]>:$source,
          Arg<MemRefRankOf<[BF16, I32], [1]>, "", [MemRead]>:$lut_ab,
          Arg<MemRefRankOf<[BF16, I32], [1]>, "", [MemRead]>:$lut_cd,
          I32Attr:$fixed_bits, I32Attr:$step_bits)>,
      Results<(outs VectorOfLengthAndType<[16], [BF16, I32]>:$result)> {
  let summary = "AIE2P table lookup by an integer index";
  let description = [{
    AMD AIEv2P-specific table lookup, the computation of
    `aie::parallel_lookup<uint16, aie::lut<4, bfloat16, bfloat16>,
    aie::lut_oor_policy::truncate>` on `bfloat16_to_int(x, fixed_bits)`:
    each lane's `x` scaled by `2^fixed_bits` to an integer (rounded as the
    core's rounding mode sets), its low 16 bits shifted right by
    `step_bits`, and the table's entry at that index, which wraps to the
    table's size. An i16 `x` is that integer itself, the `uint16` vector the
    lookup fetches; its `fixed_bits` is 0.

    The entries are bf16 or i32, as the tables' elements are, and so is the
    result: i32 entries are the computation of `aie::lut<4, uint32>`.

    The table is `lut_ab` and `lut_cd`, the two copies `aie::lut` takes, each
    in `aie::lut<4>`'s parallel-lookup layout: every 16 bf16 (or 8 i32)
    entries followed by a copy of them, so a table of `n` elements has `n / 2`
    entries, a power of two. The lookup reads both at once: they must be
    aligned to a vector register and in different memory banks.
  }];
  let assemblyFormat = [{$source `,` $lut_ab `,` $lut_cd attr-dict `:`
                         type($source) `,` type($lut_ab) `,` type($lut_cd)
                         `->` type($result)}];
  let hasVerifier = 1;
}

def AIEVec_InvOp
    : AIEVec_Op<"inv", [Pure, AllTypesMatch<["source", "result"]>]>,
      Arguments<(
          ins AnyTypeOf<[F32,
                         VectorOfLengthAndType<[16, 32], [F32]>]>:$source)>,
      Results<(
          outs AnyTypeOf<[F32,
                          VectorOfLengthAndType<[16, 32], [F32]>]>:$result)> {
  let summary = "AIE inverse";
  let description = [{
    AMD-specific intrinsic that computes the inverse (1/x) of a scalar f32
    or a vector of f32 elements.
    For AIE2P, scalar f32 is lowered to the inv intrinsic, and vector f32
    is unrolled into scalar inv intrinsic calls.
    `$result = inv(`$source`) = 1.0 / $source`.
  }];
  let assemblyFormat = "$source attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_BxorOp
    : AIEVec_Op<"bxor", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$lhs,
          VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$rhs)>,
      Results<(outs VectorOfBitWidthAndElementTypes<512, [I8, I16, I32,
                                                          BF16]>:$result)> {
  let summary = "AIE vector bitwise xor";
  let description = [{
    AMD-specific intrinsic that computes bitwise xor of two vectors and returns
    the result.
    `$result = bxor(`$lhs, $rhs`).
  }];
  let assemblyFormat = [{$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs)
                         `,` type($result)}];
  let hasVerifier = 0;
}

def AIEVec_BnegOp
    : AIEVec_Op<"bneg", [Pure, AllTypesMatch<["source", "result"]>]>,
      Arguments<(ins VectorOfBitWidthAndElementTypes<512, [I8, I16, I32,
                                                           BF16]>:$source)>,
      Results<(outs VectorOfBitWidthAndElementTypes<512, [I8, I16, I32,
                                                          BF16]>:$result)> {
  let summary = "AIE vector bitwise negation";
  let description = [{
    AMD-specific intrinsic that computes bitwise negation of a vector and
    returns the result.
    `$result = bneg(`$source`).
  }];
  let assemblyFormat = "$source attr-dict `:` type($result)";
  let hasVerifier = 0;
}

def AIEVec_BorOp
    : AIEVec_Op<"bor", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$lhs,
          VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$rhs)>,
      Results<(outs VectorOfBitWidthAndElementTypes<512, [I8, I16, I32,
                                                          BF16]>:$result)> {
  let summary = "AIE vector bitwise or";
  let description = [{
    AMD-specific intrinsic that computes bitwise or of two vectors and returns
    the result.
    `$result = bor(`$lhs, $rhs`).
  }];
  let assemblyFormat = [{$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs)
                         `,` type($result)}];
  let hasVerifier = 0;
}

def AIEVec_BandOp
    : AIEVec_Op<"band", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]>,
      Arguments<(
          ins VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$lhs,
          VectorOfBitWidthAndElementTypes<512, [I8, I16, I32, BF16]>:$rhs)>,
      Results<(outs VectorOfBitWidthAndElementTypes<512, [I8, I16, I32,
                                                          BF16]>:$result)> {
  let summary = "AIE vector bitwise and";
  let description = [{
    AMD-specific intrinsic that computes bitwise and of two vectors and returns
    the result.
    `$result = band(`$lhs, $rhs`).
  }];
  let assemblyFormat = [{$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs)
                         `,` type($result)}];
  let hasVerifier = 0;
}

def AIEVec_MatMulOp
    : AIEVec_Op<"matmul", [Pure, AllRanksMatch<["lhs", "rhs", "acc"]>,
                           AllTypesMatch<["acc", "result"]>]>,
      Arguments<(ins AIE2MatMulLHS:$lhs, AIE2MatMulRHS:$rhs, AIE2MatMulACC:$acc,
          UnitAttr:$lhs_transposed, UnitAttr:$rhs_transposed)>,
      Results<(outs AIE2MatMulACC:$result)> {
  let summary = "AIE2 matrix-multiply and accummulate";
  let description = [{
    AMD AIEv2-specific intrinsic that performs a matrix multiplications
    between `lhs` and `rhs`, and accumulates the result in `acc`.

    Operand signedness is carried in the integer element types: a signed
    element type (`si8`) sets the MAC `signX`/`signY` bit, an unsigned type
    (`ui8`) clears it. A signless element type (`i8`) is treated as signed.
    Each operand is resolved independently, and `aievec.matmul_aie2p` follows
    the same rule.

    Currently, this intrinsic supports the following type combinations:

         lhs                | rhs                | Accumulator
        :------------------:|:------------------:|:-----------------:
         `vector<4x16xi8>`  | `vector<16x8xi4>`  | `vector<4x8xi32>`
         `vector<4x8xi8>`   | `vector<8x8xi8>`   | `vector<4x8xi32>`
         `vector<4x4xi16>`  | `vector<4x8xi8>`   | `vector<4x8xi32>`
         `vector<4x2xi16>`  | `vector<2x8xi16>`  | `vector<4x8xi32>`
         `vector<2x8xi16>`  | `vector<8x8xi8>`   | `vector<2x8xi64>`
         `vector<4x8xi16>`  | `vector<8x4xi8>`   | `vector<4x4xi64>`
         `vector<2x4xi16>`  | `vector<4x8xi16>`  | `vector<2x8xi64>`
         `vector<4x4xi16>`  | `vector<4x4xi16>`  | `vector<4x4xi64>`
         `vector<4x2xi32>`  | `vector<2x4xi16>`  | `vector<4x4xi64>`
         `vector<4x8xbf16>` | `vector<8x4xbf16>` | `vector<4x4xf32>`

    The table gives `lhs` as `[m, k]` and `rhs` as `[k, n]`. With
    `lhs_transposed`, `lhs` holds the `[k, m]` transpose instead, and with
    `rhs_transposed`, `rhs` holds the `[n, k]` transpose; the shapes change
    accordingly. The lowering transposes an operand with one shuffle when the
    multiply reads it the other way. An operand that needs a transpose no
    shuffle mode provides does not verify.
  }];
  let assemblyFormat = [{$lhs `,` $rhs `,` $acc
                         (`lhs_transposed` $lhs_transposed^)?
                         (`rhs_transposed` $rhs_transposed^)?
                         attr-dict `:` type($lhs) `,` type($rhs) `into`
                         type($acc)}];
  let hasVerifier = 1;
}

def AIEVec_MatMulOp_AIE2P
    : AIEVec_Op<"matmul_aie2p", [Pure, AllRanksMatch<["lhs", "rhs", "acc"]>,
                                 AllTypesMatch<["acc", "result"]>]>,
      Arguments<(ins AIE2PMatMulLHS:$lhs, AIE2PMatMulRHS:$rhs,
          AIE2PMatMulACC:$acc, UnitAttr:$lhs_transposed,
          UnitAttr:$rhs_transposed)>,
      Results<(outs AIE2PMatMulACC:$result)> {
  let summary = "AIE2P matrix-multiply and accummulate";
  let description = [{
    AMD AIEv2P-specific intrinsic that performs a matrix multiplication
    between `lhs` and `rhs`, and accumulates the result in `acc`.

    Operand signedness is carried in the integer element types exactly as for
    `aievec.matmul`: `si8` sets the MAC `signX`/`signY` bit, `ui8` clears it,
    and a signless element type is treated as signed.

    Currently, this intrinsic supports the following type combinations:

         lhs                 | rhs                 | Accumulator
        :-------------------:|:-------------------:|:------------------:
         `vector<8x8xbf16>`  | `vector<8x8xbf16>`  | `vector<8x8xf32>`
         `vector<4x8xbf16>`  | `vector<8x4xbf16>`  | `vector<4x4xf32>`
         `vector<4x8xbf16>`  | `vector<8x8xbf16>`  | `vector<4x8xf32>`
         `vector<8x1xbf16>`  | `vector<1x8xbf16>`  | `vector<8x8xf32>`
         `vector<8x8xbf16>`  | `vector<8x4xbf16>`  | `vector<8x4xf32>`
         `vector<8x8xi8>`    | `vector<8x8xi8>`    | `vector<8x8xi32>`
         `vector<8x2xi16>`   | `vector<2x8xi16>`   | `vector<8x8xi32>`

    In the 8x8x8 and 4x8x8 bf16 multiplies through bfp16, either operand may
    be f32 instead: it is rounded to bfp16 once.

    `lhs_transposed` and `rhs_transposed` mean what they do for
    `aievec.matmul`. The bf16 multiplies through bfp16 (an `rhs` of
    `vector<8x8xbf16>`) read `rhs` as `[n, k]`, and the elementwise
    `vector<8x8xbf16>` times `vector<8x4xbf16>` multiply reads `lhs` as
    `[k, m]`; an operand stored that way needs no shuffle. Any other
    transposed operand takes one shuffle, or the `t16_8x8_lo`/`t16_8x8_hi`
    pair for an 8x8 bf16 tile.
  }];
  let assemblyFormat = [{$lhs `,` $rhs `,` $acc
                         (`lhs_transposed` $lhs_transposed^)?
                         (`rhs_transposed` $rhs_transposed^)?
                         attr-dict `:` type($lhs) `,` type($rhs) `into`
                         type($acc)}];
  let hasVerifier = 1;
}

def AIEVec_ToBFP16Op
    : AIEVec_Op<"to_bfp16", [Pure]>,
      Arguments<(ins VectorOfRankAndType<[2], [BF16, F32]>:$source,
          UnitAttr:$transpose)>,
      Results<(outs VectorOfLengthAndType<[64], [I8]>:$mantissas,
          VectorOfLengthAndType<[8], [I8]>:$exponents)> {
  let summary = "AIE2P bf16 or f32 tile to bfp16ebs8";
  let description = [{
    AMD AIEv2P-specific conversion of a bf16 or f32 tile to bfp16ebs8, the block
    floating point format of the `8x8_8x8T` matrix multiplication mode, in
    which each row of 8 values shares one exponent. The tile is `source`, or
    its transpose if `transpose` is set, and has 4 or 8 rows of 8 values.
    `mantissas` holds the 8-bit mantissas of 8 rows and `exponents` their
    exponents; for a 4-row tile, the last 4 rows are undefined.

    An f32 tile is rounded to bfp16ebs8 once, without rounding to bf16 first.

    `aievec.matmul_aie2p` on bf16 or f32 tiles is lowered as this conversion
    of each operand followed by `aievec.matmul_aie2p_bfp16`.
  }];
  let assemblyFormat = [{$source (`transpose` $transpose^)? attr-dict `:`
                         type($source) `->` type($mantissas) `,`
                         type($exponents)}];
  let hasVerifier = 1;
}

def AIEVec_LoadBFP16Op
    : AIEVec_Op<"load_bfp16">,
      Arguments<(ins Arg<MemRefRankOf<[I8], [1]>, "", [MemRead]>:$base,
          Index:$offset)>,
      Results<(outs VectorOfLengthAndType<[64], [I8]>:$mantissas,
          VectorOfLengthAndType<[8], [I8]>:$exponents)> {
  let summary = "AIE2P load of a bfp16ebs8 block";
  let description = [{
    AMD AIEv2P-specific load of the 72-byte bfp16ebs8 block at byte `offset`
    of `base`: 8 rows, each a shared exponent byte followed by 8 mantissa
    bytes. The result has the form `aievec.to_bfp16` produces. Blocks are
    not aligned to vector registers; they are read through the block-vector
    load FIFO.
  }];
  let assemblyFormat = [{$base `[` $offset `]` attr-dict `:` type($base) `->`
                         type($mantissas) `,` type($exponents)}];
  let hasVerifier = 0;
}

def AIEVec_FifoStartOp
    : AIEVec_Op<"fifo_start", [Pure]>,
      Arguments<(ins MemRefRankOf<[I8], [1]>:$base, Index:$offset)>,
      Results<(outs LLVM_DefaultPointer:$next,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count)> {
  let summary = "AIE2P start of a block-vector FIFO stream";
  let description = [{
    AMD AIEv2P-specific start of a stream on a block-vector load or store
    FIFO at byte `offset` of `base`. The FIFO starts empty. `next` (the
    address of the next memory access), `state` and `count` hold the FIFO
    state and are passed to the first
    `aievec.fifo_ld_pop_bfp16` or `aievec.fifo_st_push_bfp16` of the
    stream.
  }];
  let assemblyFormat = [{$base `[` $offset `]` attr-dict `:` type($base) `->`
                         type($state)}];
  let hasVerifier = 0;
}

def AIEVec_FifoStPushBFP16Op
    : AIEVec_Op<"fifo_st_push_bfp16", [MemoryEffects<[MemWrite]>]>,
      Arguments<(ins LLVM_DefaultPointer:$addr,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count,
          VectorOfLengthAndType<[64], [I8]>:$mantissas,
          VectorOfLengthAndType<[8], [I8]>:$exponents)>,
      Results<(outs LLVM_DefaultPointer:$next,
          VectorOfLengthAndType<[32], [I32]>:$state_out, I32:$count_out)> {
  let summary = "AIE2P next bfp16ebs8 block of a block-vector store stream";
  let description = [{
    AMD AIEv2P-specific write of `mantissas` and `exponents`, as produced by
    `aievec.to_bfp16`, as the next 72-byte bfp16ebs8 block of the store
    stream whose state is `addr`, `state` and `count`. The FIFO is flushed
    after the write. Returns the updated state. The blocks can be read back
    with `aievec.load_bfp16` or `aievec.fifo_ld_pop_bfp16`.
  }];
  let assemblyFormat = [{$addr `,` $state `,` $count `,` $mantissas `,`
                         $exponents attr-dict `:` type($state) `,`
                         type($mantissas) `,` type($exponents) `->`
                         type($state_out)}];
  let hasVerifier = 0;
}

def AIEVec_EncodeBFP16BlocksOp
    : AIEVec_Op<"encode_bfp16_blocks">,
      Arguments<(ins Arg<MemRefOf<[BF16, F32]>, "", [MemRead]>:$source,
          Index:$from, Arg<MemRefRankOf<[I8], [1]>, "", [MemWrite]>:$dest,
          Index:$offset, ConfinedAttr<I64Attr, [IntMinValue<1>]>:$blocks,
          DefaultValuedAttr<ConfinedAttr<I64Attr, [IntMinValue<1>]>,
                            "1">:$inner,
          OptionalAttr<ConfinedAttr<I64Attr, [IntMinValue<0>]>>:$stride)> {
  let summary = "AIE2P conversion of 8x8 tiles in memory to bfp16ebs8 blocks";
  let description = [{
    AMD AIEv2P-specific conversion of 8x8 tiles of `source` to bfp16ebs8
    blocks in `dest`. A tile is 64 consecutive values of `source`, 8 rows of
    8, converted as `aievec.to_bfp16` converts it. The op converts `blocks`
    runs of `inner` consecutive tiles: the first run starts at value `from`,
    and each next one `stride` values after the previous one (by default
    `inner` tiles after it, so that the runs follow each other). The blocks
    are written one after the other, 72 bytes each, from byte `offset` of
    `dest`, which has an identity layout.

    `-optimize-aievec` expands the op on AIE2P into a loop over the tiles
    that writes the blocks through a block-vector store stream.

    Example: two runs of two tiles each, 256 values apart, out of a buffer of
    32 tiles, written as 4 blocks from byte 1152 of `dst`:

    ```mlir
    aievec.encode_bfp16_blocks %src[%c64], %dst[%c1152]
        {blocks = 2 : i64, inner = 2 : i64, stride = 256 : i64}
        : memref<2048xbf16>, memref<4608xi8>
    ```
  }];
  let assemblyFormat = [{$source `[` $from `]` `,` $dest `[` $offset `]`
                         attr-dict `:` type($source) `,` type($dest)}];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// The values from the start of one run to the start of the next.
    int64_t getRunStride() { return getStride().value_or(getInner() * 64); }
    /// The number of tiles, and of blocks written.
    int64_t getNumTiles() { return getBlocks() * getInner(); }
  }];
}

def AIEVec_FifoLdPopBFP16Op
    : AIEVec_Op<"fifo_ld_pop_bfp16", [MemoryEffects<[MemRead]>]>,
      Arguments<(ins LLVM_DefaultPointer:$addr,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count,
          UnitAttr:$no_fill)>,
      Results<(outs LLVM_DefaultPointer:$next,
          VectorOfLengthAndType<[32], [I32]>:$state_out, I32:$count_out,
          VectorOfLengthAndType<[64], [I8]>:$mantissas,
          VectorOfLengthAndType<[8], [I8]>:$exponents)> {
  let summary = "AIE2P next bfp16ebs8 block of a block-vector load stream";
  let description = [{
    AMD AIEv2P-specific read of the next 72-byte bfp16ebs8 block of the load
    stream whose state is `addr`, `state` and `count`. Returns the block in
    the form `aievec.to_bfp16` produces, and the updated state. A stream
    needs one memory load per block, whereas `aievec.load_bfp16` refills
    the FIFO for every block.

    A pop consumes 576 bits and loads 512, so the FIFO is refilled before
    each pop unless `no_fill` is set. A fill loads the aligned 64 bytes around
    the address. In a stream that starts at a multiple of 64 bytes, one fill
    provides enough data for the 8 pops that follow it, as long as nothing
    else uses the FIFO in between. In one that starts `m` bytes after such a
    multiple, with `m` a multiple of 8, the first fill provides enough for
    `(64 - m) / 8` pops only.
  }];
  let assemblyFormat = [{$addr `,` $state `,` $count (`no_fill` $no_fill^)?
                         attr-dict `:`
                         type($state) `->` type($state_out) `,` type($mantissas)
                         `,` type($exponents)}];
  let hasVerifier = 0;
}

def AIEVec_MatMulBFP16Op_AIE2P
    : AIEVec_Op<"matmul_aie2p_bfp16", [Pure, AllTypesMatch<["acc", "result"]>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs_mantissas,
          VectorOfLengthAndType<[8], [I8]>:$lhs_exponents,
          VectorOfLengthAndType<[64], [I8]>:$rhs_mantissas,
          VectorOfLengthAndType<[8], [I8]>:$rhs_exponents,
          AnyTypeOf<[VectorOfShapeAndType<[8, 8], F32>,
                     VectorOfShapeAndType<[4, 8], F32>]>:$acc)>,
      Results<(outs AnyTypeOf<[VectorOfShapeAndType<[8, 8], F32>,
                               VectorOfShapeAndType<[4, 8], F32>]>:$result)> {
  let summary = "AIE2P bfp16 matrix-multiply and accumulate";
  let description = [{
    AMD AIEv2P-specific `8x8_8x8T` multiply-accumulate of two bfp16 tiles as
    produced by `aievec.to_bfp16`. Computes `acc + lhs * transpose(rhs)`,
    where `lhs` is the [m, k] tile and `rhs` the [n, k] tile. `acc` is
    [m, n]; when it has 4 rows, only the first 4 rows of `lhs` are used.
  }];
  let assemblyFormat = [{$lhs_mantissas `,` $lhs_exponents `,` $rhs_mantissas
                         `,` $rhs_exponents `,` $acc attr-dict `:`
                         type($lhs_mantissas) `,` type($lhs_exponents) `,`
                         type($rhs_mantissas) `,` type($rhs_exponents) `into`
                         type($acc)}];
  let hasVerifier = 0;
}

def AIEVec_ShuffleOp
    : AIEVec_Op<"shuffle", [Pure, AllTypesMatch<["lhs", "result"]>,
                            OptionalTypesMatchWith<
                                "result and rhs have the same type", "result",
                                "rhs", "::llvm::cast<Type>($_self)">]>,
      Arguments<(
          ins VectorOfBitWidthAndElementTypes<
              512, [I8, I16, I32, I64, I128, I256, I512, BF16, F32]>:$lhs,
          Optional<VectorOfBitWidthAndElementTypes<
              512, [I8, I16, I32, I64, I128, I256, I512, BF16, F32]>>:$rhs,
          AIEVec_ShuffleModeAttr:$mode)>,
      Results<(outs AnyVectorOfNonZeroRank:$result)> {
  let summary = "AIE2 shuffle";
  let description = [{
    AMD AIEv2-specific vector shuffle. It performs a shuffle of the elements of
    1 or 2 input vectors using the specified shuffle mode. The shuffle mode is
    specified as:

      `t<width>_<r>x<c>(_(hi|lo))?`

    where `<width>` is the bitwidth of the vector element type, `<r>` and `<c>`
    are the number of rows and columns that will be transposed to perform the
    shuffle, and, for modes that require two 512-bit vectors, `hi` and `lo`
    indicate which part of the resulting extended 1024-bit vector will be
    assembled and returned.

    E.g.: `t32_4x8` would take two 512-bit vectors, `lhs` and `rhs`, with 16
    elements of 32 bits each. The resulting vector would contain either the
    least (`lo`) or most (`hi`) significant 16 elements of the 32 element vector
    that would result from selecting, out of the concatenated vectors `lhs:rhs`,
    8 blocks of 4 elements, each block taking one of every 8 elements starting
    from the block index.

    That is, for two `vector<16xi32>` operands containing:
    ```
    lhs = [0,   1,  2,  3, ..., 15]
    rhs = [17, 18, 19, 20, ..., 31]
    ```

    The first 8 blocks would be:
    ```
    b0 = [0,  8, 16, 24]
    b1 = [1,  9, 17, 25]
    b2 = [2, 10, 18, 26]
    b3 = [3, 11, 19, 27]
       ...
    b7 = [7, 15, 23, 31]
    ```

    `t32_4x8_lo` would return first four blocks:
    ```
    result = [0, 8, 16, 24, 1, 9, 17, 25, ..., 3, 11, 19, 27]
    ```

    And `t32_4x8_hi` would return the last four blocks:
    ```
    result = [4, 12, 20, 28, 5, 13, 21, 29, ..., 7, 15, 24, 31]
    ```

    It can be seen as flattened 4x8 matrix, split in two 16-element halfs, being
    tranposed to a 8x4 arrangement. In the example above:

    ```
    lhs = [ 0,  1,  2,  3,  4,  5,  6,  7]
          [ 8,  9, 10, 11, 12, 13, 14, 15]
    rhs = [16, 17, 18, 19, 20, 21, 22, 23]
          [24, 25, 26, 27, 28, 29, 30, 31]
    ```

    Would result in:
    ```
    t32_4x8_lo = [0,  8, 16, 24]
                 [1,  9, 17, 25]
                 [2, 10, 18, 26]
                 [3, 11, 19, 27]
    t32_4x8_hi = [4, 12, 20, 28]
                 [5, 13, 21, 29]
                 [6, 14, 22, 30]
                 [7, 15, 23, 31]
    ```

    A special mode, `t16_1x2_flip`, swaps each pair of elements in a vector with
    32 16-bit elements. E.g.:
    ```
    lhs = [0, 1, 2, 3, ..., 28, 29, 30, 31]
    ```
    Would result in:
    ```
    t16_1x2_flip = [1, 0, 3, 2, ..., 29, 28, 31, 30]
    ```

    In general, mode `t<w>_<r>x<c>` reads an `r`x`c` row-major matrix of
    `w`-bit elements and returns its transpose: `out[j*r+i] = in[i*c+j]`. A
    mode whose matrix spans 1024 bits reads `lhs:rhs` and returns the `lo` or
    `hi` 512 bits. A mode whose matrix spans fewer than 512 bits reads `lhs`
    only and transposes each such block of it on its own. A mode
    `t<w>_1x<c>_flip` reverses the order of each group of `c` elements.

    The modes 48 to 55 (`t32_8x2`, `t32_2x8`, `t64_4x2`, `t64_2x4`,
    `t16_8x8_lo`, `t16_8x8_hi`, `t32_1x16_flip` and `t8_1x4_flip`) exist on
    AIE2P only. Inside an `aie.device` of another architecture they are
    rejected.

    The list of supported shuffle modes, required operands, and associated
    vector types are the following:

         Shuffle Mode       | Operands           | Types Supported
        :------------------:|:------------------:|:------------------:
         t8_8x4             | `lhs`              | `vector<64xi8>`
         t8_4x8             | ^                  | ^
         t8_8x8             | ^                  | ^
         t8_16x4            | ^                  | ^
         t8_4x16            | ^                  | ^
         t8_1x4_flip (AIE2P)| ^                  | ^
         t8_64x2_lo         | `lhs` & `rhs`      | ^
         t8_64x2_hi         | ^                  | ^
         t8_2x64_lo         | ^                  | ^
         t8_2x64_hi         | ^                  | ^
         t16_4x2            | `lhs`              | `vector<32xi16>` or `vector<32xbf16>`
         t16_2x4            | ^                  | ^
         t16_4x4            | ^                  | ^
         t16_8x2            | ^                  | ^
         t16_2x8            | ^                  | ^
         t16_8x4            | ^                  | ^
         t16_4x8            | ^                  | ^
         t16_16x2           | ^                  | ^
         t16_2x16           | ^                  | ^
         t16_1x2_flip       | ^                  | ^
         t16_32x2_lo        | `lhs` & `rhs`      | ^
         t16_32x2_hi        | ^                  | ^
         t16_2x32_lo        | ^                  | ^
         t16_2x32_hi        | ^                  | ^
         t16_16x4_lo        | ^                  | ^
         t16_16x4_hi        | ^                  | ^
         t16_4x16_lo        | ^                  | ^
         t16_4x16_hi        | ^                  | ^
         t16_8x8_lo (AIE2P) | ^                  | ^
         t16_8x8_hi (AIE2P) | ^                  | ^
         t32_4x4            | `lhs`              | `vector<16xi32>` or `vector<16xf32>`
         t32_8x2 (AIE2P)    | ^                  | ^
         t32_2x8 (AIE2P)    | ^                  | ^
         t32_1x16_flip (AIE2P) | ^               | ^
         t32_16x2_lo        | `lhs` & `rhs`      | ^
         t32_16x2_hi        | ^                  | ^
         t32_2x16_lo        | ^                  | ^
         t32_2x16_hi        | ^                  | ^
         t32_8x4_lo         | ^                  | ^
         t32_8x4_hi         | ^                  | ^
         t32_4x8_lo         | ^                  | ^
         t32_4x8_hi         | ^                  | ^
         t64_4x2 (AIE2P)    | `lhs`              | `vector<8xi64>`
         t64_2x4 (AIE2P)    | ^                  | ^
         t64_8x2_lo         | `lhs` & `rhs`      | ^
         t64_8x2_hi         | ^                  | ^
         t64_2x8_lo         | ^                  | ^
         t64_2x8_hi         | ^                  | ^
         t128_4x2_lo        | ^                  | `vector<4xi128>`
         t128_4x2_hi        | ^                  | ^
         t128_2x4_lo        | ^                  | ^
         t128_2x4_hi        | ^                  | ^
         t256_2x2_lo        | ^                  | `vector<2xi256>`
         t256_2x2_hi        | ^                  | ^
         t512_1x2_lo        | ^                  | `vector<1xi512>`
         t512_1x2_hi        | ^                  | ^
  }];
  let assemblyFormat = [{$lhs (`,` $rhs^)? $mode attr-dict `:` type($result)}];
  let hasVerifier = 1;
}

include "aie/Dialect/AIEVec/IR/AIEVecAIE4Ops.td"

#endif // AIEVEC_OPS
