//===- XLLVMAIE4IntrOps.td - XLLVM AIE4 intr. op defs. ----*- tablegen -*-====//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Defines external LLVM (XLLVM) intrinsic operations for AIE4 devices.
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_XLLVM_IR_XLLVMAIE4INTROPS_TD
#define AIE_DIALECT_XLLVM_IR_XLLVMAIE4INTROPS_TD

include "aie/Dialect/XLLVM/IR/XLLVM.td"
include "aie/Dialect/XLLVM/IR/XLLVMTypeConstraints.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// `AIEVecIntrOpBase` comes from XLLVMAIE2IntrOps.td, included first.
class AIEVec4_IntrOp<string mnemonic, list<Trait> traits = [],
                     int numResults = 1>
    : AIEVecIntrOpBase<"aie4", mnemonic, traits, numResults>;

//===----------------------------------------------------------------------===//
// AIE4 vector-MAC configuration word
//===----------------------------------------------------------------------===//
//
// Peano does not validate the i32 conf word of the MUL/MAC intrinsics; a bad
// field silently gives wrong results. MLIR therefore models its fields as
// range-verified attributes (bit 0 zero_acc, bits 2:1 amode, bits 4:3 bmode)
// and encodes them at translation. Unmodelled bits are emitted as zero.

def AIE4_AMode_Int : I32EnumAttrCase<"Int", 0, "int">;
def AIE4_AMode_Float : I32EnumAttrCase<"Float", 1, "float">;
def AIE4_AMode_Res2 : I32EnumAttrCase<"Res2", 2, "reserved2">;
def AIE4_AMode_Res3 : I32EnumAttrCase<"Res3", 3, "reserved3">;

def AIE4_AMode
    : I32EnumAttr<"AIE4AMode",
                  "AIE4 vector multiplier arithmetic mode (conf bits 2:1)",
                  [AIE4_AMode_Int, AIE4_AMode_Float, AIE4_AMode_Res2,
                   AIE4_AMode_Res3]> {
  let cppNamespace = "::xilinx::xllvm";
}

// Block mode 1 selects i16 x i16 -> i32; 3 is used for f32.
def AIE4_BMode_Mode0 : I32EnumAttrCase<"Mode0", 0, "mode0">;
def AIE4_BMode_16x16 : I32EnumAttrCase<"Mode16x16", 1, "m16x16">;
def AIE4_BMode_Mode2 : I32EnumAttrCase<"Mode2", 2, "mode2">;
def AIE4_BMode_32x32 : I32EnumAttrCase<"Mode32x32", 3, "m32x32">;

def AIE4_BMode
    : I32EnumAttr<"AIE4BMode",
                  "AIE4 vector multiplier block mode (conf bits 4:3)",
                  [AIE4_BMode_Mode0, AIE4_BMode_16x16, AIE4_BMode_Mode2,
                   AIE4_BMode_32x32]> {
  let cppNamespace = "::xilinx::xllvm";
}

// Integer operand signedness: conf bit 8 selects signed RHS, bit 9 signed LHS.
def AIE4_OperandSign_Unsigned : I32EnumAttrCase<"Unsigned", 0, "unsigned">;
def AIE4_OperandSign_Signed : I32EnumAttrCase<"Signed", 1, "signed">;

def AIE4_OperandSign
    : I32EnumAttr<"AIE4OperandSign",
                  "AIE4 integer multiplier per-operand signedness",
                  [AIE4_OperandSign_Unsigned, AIE4_OperandSign_Signed]> {
  let cppNamespace = "::xilinx::xllvm";
}

//===----------------------------------------------------------------------===//
// MUL
//===----------------------------------------------------------------------===//

// The float MUL/MAC/MSC intrinsics read crFPVMask/crVecRnd and update
// srFPVFlags, so none of these ops is Pure.
def MulEwiseFpConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "I1024.I1024.ACC1024.fp.mul.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode)> {
  let summary = "AIE4 elementwise f32 vector multiply (vmul.f)";

  // Append the attributes, encoded as the conf word, as the last argument.
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I1024.I1024.ACC1024.fp.mul.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4MulConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode()));
    (void) inst;
    $res = inst;
  }];
}

// Shared with AIEVec through AIE4CtrlRegResources.h.
def AIE4_CRVecSatResource : Resource<"::xilinx::xllvm::AIE4CRVecSatResource">;

defvar AIE4_MacEffects = MemoryEffects<[MemRead<AIE4_CRVecSatResource>]>;

//===----------------------------------------------------------------------===//
// MAC
//===----------------------------------------------------------------------===//

def MacEwiseIntConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "I512.I512.ACC1024.mac.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>>,
           AIE4_MacEffects]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$acc,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode,
          AIE4_OperandSign:$lhsSign, AIE4_OperandSign:$rhsSign)> {
  let summary = "AIE4 elementwise i16 x i16 -> i32 vector MAC (vmac)";
  let description = [{
    Multiplies the input lanes and accumulates into i32 lanes according to
    the configuration attributes. `lhsSign` and `rhsSign` explicitly select
    each operand's signedness. The instruction reads `crVecSat`.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I512.I512.ACC1024.mac.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4MacConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode(),
                          op.getLhsSign(), op.getRhsSign()));
    (void) inst;
    $res = inst;
  }];
}

def MacEwiseFpConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "I1024.I1024.ACC1024.fp.mac.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode)> {
  let summary = "AIE4 elementwise f32 vector multiply-accumulate (vmac.f)";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I1024.I1024.ACC1024.fp.mac.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4MulConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode()));
    (void) inst;
    $res = inst;
  }];
}

def MscEwiseFpConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "I1024.I1024.ACC1024.fp.msc.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode)> {
  let summary = "AIE4 elementwise f32 vector multiply-subtract (vmsc.f)";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I1024.I1024.ACC1024.fp.msc.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4MulConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode()));
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// bf16 x bf16 -> f32 accumulator MUL/MAC
//===----------------------------------------------------------------------===//
//
// The 64-lane bf16-result multiply is a different intrinsic.
def MulEwiseBf16ConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "bf16.I512.bf16.I512.ACC1024.fp.mul.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode,
          UnitAttr:$xIsBf16, UnitAttr:$yIsBf16)> {
  let summary = "AIE4 elementwise bf16 x bf16 -> f32 vector multiply (vmul.f)";
  let description = [{
    The bf16 operands use 512-bit `x` registers; the f32 result uses a
    1024-bit `y` accumulator.
  }];
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.bf16.I512.bf16.I512.ACC1024.fp.mul.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4Bf16FpConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode(),
                          op.getXIsBf16(), op.getYIsBf16()));
    (void) inst;
    $res = inst;
  }];
}

def MacEwiseBf16ConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "bf16.I512.bf16.I512.ACC1024.fp.mac.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode,
          UnitAttr:$xIsBf16, UnitAttr:$yIsBf16)> {
  let summary = "AIE4 elementwise bf16 x bf16 -> f32 vector MAC (vmac.f)";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.bf16.I512.bf16.I512.ACC1024.fp.mac.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4Bf16FpConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode(),
                          op.getXIsBf16(), op.getYIsBf16()));
    (void) inst;
    $res = inst;
  }];
}

def MscEwiseBf16ConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "bf16.I512.bf16.I512.ACC1024.fp.msc.ewise.conf",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$rhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$acc,
          UnitAttr:$zeroAcc, AIE4_AMode:$amode, AIE4_BMode:$bmode,
          UnitAttr:$xIsBf16, UnitAttr:$yIsBf16)> {
  let summary =
      "AIE4 elementwise bf16 x bf16 -> f32 vector multiply-subtract (vmsc.f)";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.bf16.I512.bf16.I512.ACC1024.fp.msc.ewise.conf",
                      ::xilinx::xllvm::encodeAIE4Bf16FpConf(
                          op.getZeroAcc(), op.getAmode(), op.getBmode(),
                          op.getXIsBf16(), op.getYIsBf16()));
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// f32 add and subtract
//===----------------------------------------------------------------------===//
//
// VADD.f, VSUB.f, ADD.f and SUB.f, which round by crVecRnd (see
// aievec.aie4.set_ctrl_reg for why they, not a generic fadd, are used). The
// vector forms take conf 0: no operand zeroed or negated.

class AIE4VAddSubFloatIntrOp<string name>
    : AIEVec4_IntrOp<
          name#".I1024.I1024",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$lhs,
          FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$rhs)> {
  let summary = "AIE4 elementwise f32 vector "#name#" (by crVecRnd)";
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.}]#name#[{.I1024.I1024", /*conf=*/0u);
    (void) inst;
    $res = inst;
  }];
}

def VAdd32fAIE4IntrOp : AIE4VAddSubFloatIntrOp<"vadd32f">;
def VSub32fAIE4IntrOp : AIE4VAddSubFloatIntrOp<"vsub32f">;

class AIE4AddSubFp32IntrOp<string name>
    : AIEVec4_IntrOp<name#".fp32", [TypeIs<"res", F32>]>,
      Arguments<(ins F32:$lhs, F32:$rhs)> {
  let summary = "AIE4 scalar f32 "#name#" (by crVecRnd)";
}

def AddFp32AIE4IntrOp : AIE4AddSubFp32IntrOp<"add">;
def SubFp32AIE4IntrOp : AIE4AddSubFp32IntrOp<"sub">;

//===----------------------------------------------------------------------===//
// Control registers
//===----------------------------------------------------------------------===//
//
// `reg` is an attribute: the intrinsics take the register id as an
// immediate. Without traits both ops have unknown effects, which keeps them
// in order with every op that has effects, such as the mode-reading
// intrinsics; a pure op may still move across them.

def GetCtrlRegAIE4IntrOp : AIEVec4_IntrOp<"get.ctrl.reg", [TypeIs<"res", I32>]>,
                           Arguments<(ins I32Attr:$reg)> {
  let summary = "AIE4 read a control register";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst, "llvm.aie4.get.ctrl.reg",
                      op.getReg());
    (void) inst;
    $res = inst;
  }];
}

def SetCtrlRegAIE4IntrOp : AIEVec4_IntrOp<"set.ctrl.reg", [], /*numResults=*/0>,
                           Arguments<(ins I32:$value, I32Attr:$reg)> {
  let summary = "AIE4 write a control register";

  let llvmBuilder = [{
    ::xilinx::xllvm::createAIE4SetCtrlRegCall(builder, moduleTranslation,
                                              &opInst, op.getReg());
  }];
}

//===----------------------------------------------------------------------===//
// SRS
//===----------------------------------------------------------------------===//

def AIE4_SRSSign_Unsigned : I32EnumAttrCase<"Unsigned", 0, "unsigned">;
def AIE4_SRSSign_Signed : I32EnumAttrCase<"Signed", 1, "signed">;

def AIE4_SRSSign : I32EnumAttr<"AIE4SRSSign",
                               "AIE4 SRS signedness (selects the "
                               "srssign0/srssign1 instruction form)",
                               [AIE4_SRSSign_Unsigned, AIE4_SRSSign_Signed]> {
  let cppNamespace = "::xilinx::xllvm";
}

def I512V32Acc32SrsAIE4IntrOp
    : AIEVec4_IntrOp<
          "I512.v32.acc32.srs",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$acc,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<59>]>:$shift,
          AIE4_SRSSign:$sign)> {
  let summary = "AIE4 shift-round-saturate i32 accumulator -> i16 (vsrs.2x)";
  let description = [{
    Narrows the accumulator using SRS. The verified attributes `shift`
    (0..59) and `sign` (unsigned=0, signed=1) become trailing i32 arguments
    in that order. The hardware encodes left shifts as 60..63; they are not
    exposed.

    Rounds by the current `crRnd` and saturates by the current `crSat`, and
    writes SRS overflow status. Peano sets `crSRSMode` to zero before the SRS.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I512.v32.acc32.srs",
                      ::llvm::ArrayRef<uint32_t>{
                          (uint32_t) op.getShift(),
                          (uint32_t) op.getSign()});
    (void) inst;
    $res = inst;
  }];
}

def I512V64Acc32SrsAIE4IntrOp
    : AIEVec4_IntrOp<
          "I512.v64.acc32.srs",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>:$acc,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<59>]>:$shift,
          AIE4_SRSSign:$sign)> {
  let summary = "AIE4 shift-round-saturate i32 accumulator -> i8 (vsrs.4x)";
  let description = [{
    Narrows i32 lanes to i8. `shift` (0..59) and `sign` (unsigned=0,
    signed=1) become trailing i32 arguments. Left shifts are not supported.

    Reads `crRnd` and `crSat` without changing them and writes SRS overflow
    status. Peano sets `crSRSMode` to zero before the SRS.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I512.v64.acc32.srs",
                      ::llvm::ArrayRef<uint32_t>{
                          (uint32_t) op.getShift(),
                          (uint32_t) op.getSign()});
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// UPS
//===----------------------------------------------------------------------===//

def AIE4_UPSSign_Unsigned : I32EnumAttrCase<"Unsigned", 0, "unsigned">;
def AIE4_UPSSign_Signed : I32EnumAttrCase<"Signed", 1, "signed">;

def AIE4_UPSSign : I32EnumAttr<"AIE4UPSSign",
                               "AIE4 UPS signedness (selects the "
                               "upssign0/upssign1 instruction form)",
                               [AIE4_UPSSign_Unsigned, AIE4_UPSSign_Signed]> {
  let cppNamespace = "::xilinx::xllvm";
}

// Reads crSat/crUPSMode/upsSign and updates srUPS_of.
def Acc32V32I512UpsAIE4IntrOp
    : AIEVec4_IntrOp<
          "acc32.v32.I512.ups",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>:$src,
          ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<31>]>:$shift,
          AIE4_UPSSign:$sign)> {
  let summary = "AIE4 up-shift i16 vector -> i32 accumulator (vups.2x)";
  let description = [{
    `shift` is in 0..31. Automatic integer widening uses only shift zero;
    explicit nonzero shifts can overflow according to the ambient modes.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.acc32.v32.I512.ups",
                      ::llvm::ArrayRef<uint32_t>{
                          (uint32_t) op.getShift(),
                          (uint32_t) op.getSign()});
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// Unpack
//===----------------------------------------------------------------------===//

// Pure: the backend sets the unpack size itself. AIE4_UPSSign doubles as
// the unpack signedness (0 zero-extends, 1 sign-extends).
def UnpackI512I16I8AIE4IntrOp
    : AIEVec4_IntrOp<
          "unpack.I512.I16.I8",
          [Pure,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I8]>:$src,
          AIE4_UPSSign:$sign)> {
  let summary = "AIE4 widen i8 vector -> i16 vector, exact (vunpack)";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.unpack.I512.I16.I8",
                      ::llvm::ArrayRef<uint32_t>{(uint32_t) op.getSign()});
    (void) inst;
    $res = inst;
  }];
}

// Exact bf16 widening has no control-register dependencies.
def V32Bf16ToV32AccFloatAIE4IntrOp
    : AIEVec4_IntrOp<
          "v32bf16.to.v32accfloat",
          [Pure,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$src)> {
  let summary =
      "AIE4 widen bf16 vector -> f32 accumulator, exact (vconv.fp32.bf16)";
}

// Reads crRnd and crF2FMask, and to f16 also crFPConvSat; updates
// srF2FFlags. crRnd == 0 rounds toward negative infinity.
class AIE4AccFloatNarrowIntrOp<int lanes, Type elemTy, string elemName,
                               string format>
    : AIEVec4_IntrOp<
          "v"#lanes#"accfloat.to.v"#lanes#elemName,
          [TypeIs<"res",
                  FixedVectorOfRankAndLengthAndType<[1], [lanes], [elemTy]>>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [lanes], [F32]>:$src)> {
  let summary = "AIE4 narrow f32 accumulator -> "#format#" vector, ambient "
                "rounding (vconv."#format#".fp32)";
}

def V32AccFloatToV32Bfloat16AIE4IntrOp
    : AIE4AccFloatNarrowIntrOp<32, BF16, "bfloat16", "bf16">;
def V64AccFloatToV64Bfloat16AIE4IntrOp
    : AIE4AccFloatNarrowIntrOp<64, BF16, "bfloat16", "bf16">;
def V64AccFloatToV64Float16AIE4IntrOp
    : AIE4AccFloatNarrowIntrOp<64, F16, "float16", "fp16">;

//===----------------------------------------------------------------------===//
// Float -> integer conversion
//===----------------------------------------------------------------------===//
//
// `scale` is a binary exponent applied first; rounding comes from `crRnd`.

def V32FloatToV32Int32AIE4IntrOp
    : AIEVec4_IntrOp<
          "v32float.to.v32int32",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src,
          ConfinedAttr<I32Attr, [IntMinValue<-32>, IntMaxValue<31>]>:$scale,
          AIE4_SRSSign:$sign)> {
  let summary = "AIE4 convert f32 vector -> i32 vector, ambient rounding";

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.v32float.to.v32int32",
                      ::llvm::ArrayRef<uint32_t>{
                          (uint32_t) op.getScale(),
                          (uint32_t) op.getSign()});
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// Integer min/max/compare/select ("vadd" opsel multiplexer)
//===----------------------------------------------------------------------===//
//
// The 128-lane i8 form is not exposed: its mask exceeds 64 bits.
def AIE4_VCmpOpSel_MinGe : I32EnumAttrCase<"MinGe", 13, "min_ge">;
def AIE4_VCmpOpSel_MaxLt : I32EnumAttrCase<"MaxLt", 14, "max_lt">;
def AIE4_VCmpOpSel_Lt : I32EnumAttrCase<"Lt", 15, "lt">;
def AIE4_VCmpOpSel_Ge : I32EnumAttrCase<"Ge", 17, "ge">;

def AIE4_VCmpOpSel : I32EnumAttr<"AIE4VCmpOpSel",
                                 "AIE4 vadd-family opsel value selecting "
                                 "min/max/compare (int forms only)",
                                 [AIE4_VCmpOpSel_MinGe, AIE4_VCmpOpSel_MaxLt,
                                  AIE4_VCmpOpSel_Lt, AIE4_VCmpOpSel_Ge]> {
  let cppNamespace = "::xilinx::xllvm";
}

class AIE4VCmpIntrOp<string mnemonic, Type vecTy, Type maskTy>
    : AIEVec4_IntrOp<mnemonic, [TypeIs<"res", LLVM_StructOf<[vecTy, maskTy]>>],
                     /*numResults=*/2>,
      Arguments<(ins vecTy:$lhs, vecTy:$rhs, AIE4_OperandSign:$sign,
          AIE4_VCmpOpSel:$opsel)> {
  let summary = "AIE4 vector min/max/compare (vmin_ge/vmax_lt/vlt/vge)";
  let description = [{
    The result struct contains a vector in field 0 and a packed per-lane
    mask in field 1. Field 0 holds min/max results for `MinGe`/`MaxLt` and
    must remain unused for `Lt`/`Ge`, which produce only a mask.

    `sign` selects `vaddSign0` (unsigned) or `vaddSign1` (signed), relying on
    their ABI values. The mask uses the native `vsel` selector type: `i32`
    for up to 32 lanes, or `vector<2xi32>` for 64 lanes.

    LLVM translation appends `sign`, `opsel`, and the required `fporder = 0`.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.}]#mnemonic#[{",
                      ::llvm::ArrayRef<uint32_t>{
                          (uint32_t) op.getSign(),
                          (uint32_t) op.getOpsel(),
                          0u});
    (void) inst;
    $res = inst;
  }];
}

def VAdd8I512CmpAIE4IntrOp
    : AIE4VCmpIntrOp<"vadd8.512",
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
                     FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>>;
def VAdd16I512CmpAIE4IntrOp
    : AIE4VCmpIntrOp<"vadd16.512",
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>, I32>;
def VAdd16I1024CmpAIE4IntrOp
    : AIE4VCmpIntrOp<"vadd16.1024",
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>>;
def VAdd32I512CmpAIE4IntrOp
    : AIE4VCmpIntrOp<"vadd32.512",
                     FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>, I32>;
def VAdd32I1024CmpAIE4IntrOp
    : AIE4VCmpIntrOp<"vadd32.1024",
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>, I32>;

// The intrinsic takes (lhs, rhs, sign, opsel = 2, sel, fporder = 0); the mask
// sits between literals, hence the dedicated builder.
class AIE4VSelIntrOp<string mnemonic, Type vecTy, Type maskTy>
    : AIEVec4_IntrOp<mnemonic, [TypeIs<"res", vecTy>]>,
      Arguments<(ins vecTy:$lhs, vecTy:$rhs, maskTy:$sel)> {
  let summary = "AIE4 vector lane select (vsel)";
  let description = [{
    Selects lane i of `lhs` when mask bit i is clear, or lane i of `rhs`
    when it is set.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4SelIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.}]#mnemonic#[{",
                      /*sign=*/0u);
    (void) inst;
    $res = inst;
  }];
}

def VAdd8I512SelAIE4IntrOp
    : AIE4VSelIntrOp<"vadd8.mask.512",
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>,
                     FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>>;
def VAdd16I512SelAIE4IntrOp
    : AIE4VSelIntrOp<"vadd16.mask.512",
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I16]>, I32>;
def VAdd16I1024SelAIE4IntrOp
    : AIE4VSelIntrOp<"vadd16.mask.1024",
                     FixedVectorOfRankAndLengthAndType<[1], [64], [I16]>,
                     FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>>;
def VAdd32I512SelAIE4IntrOp
    : AIE4VSelIntrOp<"vadd32.mask.512",
                     FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>, I32>;
def VAdd32I1024SelAIE4IntrOp
    : AIE4VSelIntrOp<"vadd32.mask.1024",
                     FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>, I32>;

//===----------------------------------------------------------------------===//
// Float min/max/compare selectors for the vaddfloat-family intrinsics
//===----------------------------------------------------------------------===//
//
// Selector values differ by element format; note fp32 GE=48, LT=49.
def AIE4_VFCmpOpSel_Bf16MinGe : I32EnumAttrCase<"Bf16MinGe", 20, "bf16_min_ge">;
def AIE4_VFCmpOpSel_Bf16MaxLt : I32EnumAttrCase<"Bf16MaxLt", 24, "bf16_max_lt">;
def AIE4_VFCmpOpSel_Bf16Lt : I32EnumAttrCase<"Bf16Lt", 40, "bf16_lt">;
def AIE4_VFCmpOpSel_Bf16Ge : I32EnumAttrCase<"Bf16Ge", 44, "bf16_ge">;
def AIE4_VFCmpOpSel_Fp16MinGe : I32EnumAttrCase<"Fp16MinGe", 21, "fp16_min_ge">;
def AIE4_VFCmpOpSel_Fp16MaxLt : I32EnumAttrCase<"Fp16MaxLt", 25, "fp16_max_lt">;
def AIE4_VFCmpOpSel_Fp16Lt : I32EnumAttrCase<"Fp16Lt", 41, "fp16_lt">;
def AIE4_VFCmpOpSel_Fp16Ge : I32EnumAttrCase<"Fp16Ge", 45, "fp16_ge">;
def AIE4_VFCmpOpSel_Fp32MinGe : I32EnumAttrCase<"Fp32MinGe", 36, "fp32_min_ge">;
def AIE4_VFCmpOpSel_Fp32MaxLt : I32EnumAttrCase<"Fp32MaxLt", 37, "fp32_max_lt">;
def AIE4_VFCmpOpSel_Fp32Ge : I32EnumAttrCase<"Fp32Ge", 48, "fp32_ge">;
def AIE4_VFCmpOpSel_Fp32Lt : I32EnumAttrCase<"Fp32Lt", 49, "fp32_lt">;

def AIE4_VFCmpOpSel
    : I32EnumAttr<
          "AIE4VFCmpOpSel",
          "AIE4 float min/max/compare selector for the operand element format",
          [AIE4_VFCmpOpSel_Bf16MinGe, AIE4_VFCmpOpSel_Bf16MaxLt,
           AIE4_VFCmpOpSel_Bf16Lt, AIE4_VFCmpOpSel_Bf16Ge,
           AIE4_VFCmpOpSel_Fp16MinGe, AIE4_VFCmpOpSel_Fp16MaxLt,
           AIE4_VFCmpOpSel_Fp16Lt, AIE4_VFCmpOpSel_Fp16Ge,
           AIE4_VFCmpOpSel_Fp32MinGe, AIE4_VFCmpOpSel_Fp32MaxLt,
           AIE4_VFCmpOpSel_Fp32Ge, AIE4_VFCmpOpSel_Fp32Lt]> {
  let cppNamespace = "::xilinx::xllvm";
}

def AIE4_Bf16VFCmpOpSel
    : ConfinedAttr<
          AIE4_VFCmpOpSel, [IntIsOneOf<[AIE4_VFCmpOpSel_Bf16MinGe.value,
                                        AIE4_VFCmpOpSel_Bf16MaxLt.value,
                                        AIE4_VFCmpOpSel_Bf16Lt.value,
                                        AIE4_VFCmpOpSel_Bf16Ge.value]>]>;
def AIE4_Fp16VFCmpOpSel
    : ConfinedAttr<
          AIE4_VFCmpOpSel, [IntIsOneOf<[AIE4_VFCmpOpSel_Fp16MinGe.value,
                                        AIE4_VFCmpOpSel_Fp16MaxLt.value,
                                        AIE4_VFCmpOpSel_Fp16Lt.value,
                                        AIE4_VFCmpOpSel_Fp16Ge.value]>]>;
def AIE4_Fp32VFCmpOpSel
    : ConfinedAttr<
          AIE4_VFCmpOpSel, [IntIsOneOf<[AIE4_VFCmpOpSel_Fp32MinGe.value,
                                        AIE4_VFCmpOpSel_Fp32MaxLt.value,
                                        AIE4_VFCmpOpSel_Fp32Ge.value,
                                        AIE4_VFCmpOpSel_Fp32Lt.value]>]>;

def AIE4_CRFPOrderResource : Resource<"::xilinx::xllvm::AIE4CRFPOrderResource">;

class AIE4VFCmpIntrOp<string mnemonic, Type vecTy, Type maskTy, Attr opselAttr>
    : AIEVec4_IntrOp<mnemonic,
                     [MemoryEffects<[MemRead<AIE4_CRFPOrderResource>]>,
                      TypeIs<"res", LLVM_StructOf<[vecTy, maskTy]>>],
                     /*numResults=*/2>,
      Arguments<(ins vecTy:$lhs, vecTy:$rhs, opselAttr:$opsel)> {
  let summary = "AIE4 float vector min/max/compare (vmin_ge/vmax_lt/vlt/vge, "
                "float forms)";
  let description = [{
    Native float min/max/compare using ambient `crFPOrder`. The intrinsic
    receives literal zero for `sign` (ignored) and `fporder`; the backend
    does not change the ordering mode for that literal.

    Translation uses a `noinline` helper with `llvm.sideeffect` to preserve
    ordering across mode changes during optimization and scheduling. This
    adds call overhead until Peano models the intrinsic's FPOrder dependency.

    The vector result is undefined for `Lt`/`Ge` selectors.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4FPOrderIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.}]#mnemonic#[{",
                      (uint32_t) op.getOpsel());
    (void) inst;
    $res = inst;
  }];
}

def VAddBf16I512CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddbfloat16.512",
                      FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>, I32,
                      AIE4_Bf16VFCmpOpSel>;
def VAddBf16I1024CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddbfloat16.1024",
                      FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>,
                      FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>,
                      AIE4_Bf16VFCmpOpSel>;
def VAddFp16I512CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddfloat16.512",
                      FixedVectorOfRankAndLengthAndType<[1], [32], [F16]>, I32,
                      AIE4_Fp16VFCmpOpSel>;
def VAddFp16I1024CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddfloat16.1024",
                      FixedVectorOfRankAndLengthAndType<[1], [64], [F16]>,
                      FixedVectorOfRankAndLengthAndType<[1], [2], [I32]>,
                      AIE4_Fp16VFCmpOpSel>;
def VAddFp32I512CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddfloat.512",
                      FixedVectorOfRankAndLengthAndType<[1], [16], [F32]>, I32,
                      AIE4_Fp32VFCmpOpSel>;
def VAddFp32I1024CmpAIE4IntrOp
    : AIE4VFCmpIntrOp<"vaddfloat.1024",
                      FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>, I32,
                      AIE4_Fp32VFCmpOpSel>;

//===----------------------------------------------------------------------===//
// 1024-bit vector reductions (min/max/add, i32 and f32)
//===----------------------------------------------------------------------===//
//
// Only 1024-bit forms exist. Pure: no memory or control-register access.

class AIE4IntReduceIntrOp<string mnemonic>
    : AIEVec4_IntrOp<mnemonic, [Pure, TypeIs<"res", I32>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>:$src,
          I32:$seed)> {
  let summary = "AIE4 i32 1024-bit vector reduction (vminr/vmaxr/vaddr)";
  let description = [{
    The seed takes part in the reduction. Peano selects the unseeded
    instruction when the seed is a constant zero. That is right for `add`,
    where zero is the identity, but drops the seed of `min` and `max`: a zero
    seed then gives the reduction of `src` alone. Lower a seeded min/max as
    an unseeded reduction followed by a scalar min/max.
  }];
}

def MinReduceI1024AIE4IntrOp : AIE4IntReduceIntrOp<"min.reduce.I1024">;
def MaxReduceI1024AIE4IntrOp : AIE4IntReduceIntrOp<"max.reduce.I1024">;
def AddReduceI1024AIE4IntrOp : AIE4IntReduceIntrOp<"add.reduce.I1024">;

class AIE4FpReduceIntrOp<string mnemonic>
    : AIEVec4_IntrOp<mnemonic, [Pure, TypeIs<"res", F32>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src)> {
  let summary =
      "AIE4 f32 1024-bit vector reduction, no seed (vminr.f/vmaxr.f/vaddr.f)";
}

class AIE4FpReduceSclIntrOp<string mnemonic>
    : AIEVec4_IntrOp<mnemonic, [Pure, TypeIs<"res", F32>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src,
          F32:$seed)> {
  let summary =
      "AIE4 f32 1024-bit vector reduction, with seed (vminr.f/vmaxr.f/vaddr.f)";
  let description = [{
    For `add`, VADDR.f accumulates in a wider adder and rounds once. Its
    result can differ from a sequential f32 sum.
  }];
}

def MinReduceFP1024AIE4IntrOp : AIE4FpReduceIntrOp<"min.reduce.FP1024">;
def MinReduceFP1024SclAIE4IntrOp
    : AIE4FpReduceSclIntrOp<"min.reduce.FP1024.scl">;
def MaxReduceFP1024AIE4IntrOp : AIE4FpReduceIntrOp<"max.reduce.FP1024">;
def MaxReduceFP1024SclAIE4IntrOp
    : AIE4FpReduceSclIntrOp<"max.reduce.FP1024.scl">;
def AddReduceFP1024AIE4IntrOp : AIE4FpReduceIntrOp<"add.reduce.FP1024">;
def AddReduceFP1024SclAIE4IntrOp
    : AIE4FpReduceSclIntrOp<"add.reduce.FP1024.scl">;

//===----------------------------------------------------------------------===//
// Shuffle
//===----------------------------------------------------------------------===//
//
// Peano's AIE4 shuffle mode values; only these modes are supported.
def AIE4_ShuffleMode_T32_4X4 : I32EnumAttrCase<"T32_4X4", 90, "t32_4x4">;
def AIE4_ShuffleMode_T8_8X8 : I32EnumAttrCase<"T8_8X8", 72, "t8_8x8">;
def AIE4_ShuffleMode_T32_2X16_LO
    : I32EnumAttrCase<"T32_2X16_LO", 66, "t32_2x16_lo">;
def AIE4_ShuffleMode_T32_2X16_HI
    : I32EnumAttrCase<"T32_2X16_HI", 67, "t32_2x16_hi">;
def AIE4_ShuffleMode_T16_2X32_LO
    : I32EnumAttrCase<"T16_2X32_LO", 82, "t16_2x32_lo">;
def AIE4_ShuffleMode_T16_2X32_HI
    : I32EnumAttrCase<"T16_2X32_HI", 83, "t16_2x32_hi">;
def AIE4_ShuffleMode_T8_2X64_LO
    : I32EnumAttrCase<"T8_2X64_LO", 98, "t8_2x64_lo">;
def AIE4_ShuffleMode_T8_2X64_HI
    : I32EnumAttrCase<"T8_2X64_HI", 99, "t8_2x64_hi">;

def AIE4_ShuffleMode
    : I32EnumAttr<
          "AIE4ShuffleMode",
          "AIE4 vshuffle mode (register operand, verified at compile time)",
          [AIE4_ShuffleMode_T32_4X4, AIE4_ShuffleMode_T8_8X8,
           AIE4_ShuffleMode_T32_2X16_LO, AIE4_ShuffleMode_T32_2X16_HI,
           AIE4_ShuffleMode_T16_2X32_LO, AIE4_ShuffleMode_T16_2X32_HI,
           AIE4_ShuffleMode_T8_2X64_LO, AIE4_ShuffleMode_T8_2X64_HI]> {
  let cppNamespace = "::xilinx::xllvm";
}

def ShuffleAIE4IntrOp
    : AIEVec4_IntrOp<
          "vshuffle",
          [Pure,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>:$xsrc0,
          FixedVectorOfRankAndLengthAndType<[1], [16], [I32]>:$xsrc1,
          AIE4_ShuffleMode:$mode)> {
  let summary = "AIE4 512-bit vector shuffle/transpose (vshuffle)";
  let description = [{
    Shuffles two 512-bit vectors according to `mode`. The single-operand
    modes (`t32_4x4`, `t8_8x8`) ignore `xsrc1`; callers can pass `xsrc0`
    for both operands.
  }];

  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.vshuffle",
                      (uint32_t) op.getMode());
    (void) inst;
    $res = inst;
  }];
}

//===----------------------------------------------------------------------===//
// Approximate transcendentals (vexp2, vtanh)
//===----------------------------------------------------------------------===//
//
// Pure: the intrinsics are IntrNoMem, raise no FP flags, and read no
// control registers. Callers supply VEXP2's input bias.

def Exp2AIE4IntrOp
    : AIEVec4_IntrOp<"exp2", [Pure,
                              TypeIs<"res", FixedVectorOfRankAndLengthAndType<
                                                [1], [32], [BF16]>>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src)> {
  let summary = "AIE4 biased base-2 exponential, bf16 result (vexp2.bf16)";
}

def Exp2Bf20AIE4IntrOp
    : AIEVec4_IntrOp<
          "exp2.bf20",
          [Pure,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src)> {
  let summary = "AIE4 biased base-2 exponential, f32 result with 11 LSBs "
                "cleared (vexp2.fp32)";
}

def TanhAIE4IntrOp
    : AIEVec4_IntrOp<"tanh", [Pure,
                              TypeIs<"res", FixedVectorOfRankAndLengthAndType<
                                                [1], [32], [BF16]>>]>,
      Arguments<(
          ins FixedVectorOfRankAndLengthAndType<[1], [32], [F32]>:$src)> {
  let summary = "AIE4 hyperbolic tangent, bf16-truncated input (vtanh)";
}

//===----------------------------------------------------------------------===//
// Scalar reciprocal and reciprocal square root
//===----------------------------------------------------------------------===//

// Both read crFPNlfMask and write the srFPNlf status flags, so neither
// wrapper is Pure. Neither has a vector form; callers unroll.
def InvsqrtAIE4IntrOp : AIEVec4_IntrOp<"invsqrt", [TypeIs<"res", F32>]>,
                        Arguments<(ins F32:$src)> {
  let summary = "AIE4 scalar f32 reciprocal square root (invsqrt)";
}

def InvAIE4IntrOp : AIEVec4_IntrOp<"inv", [TypeIs<"res", F32>]>,
                    Arguments<(ins F32:$src)> {
  let summary = "AIE4 scalar f32 reciprocal (inv)";
}

//===----------------------------------------------------------------------===//
// Stream reads
//===----------------------------------------------------------------------===//

// Match aie.get_stream's generic intrinsic signature to share its declaration.
def GetSsAIE4IntrOp
    : AIEVec4_IntrOp<
          "get.ss",
          [TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [32], [I32]>>]>,
      Arguments<(ins I32:$port)> {
  let summary = "AIE4 read 1024 bits from a stream port (vmovb y, ss)";
  let description = [{
    Pops one 1024-bit word from input stream `port`, blocking until
    available. Consuming stream data is a side effect.
  }];
}

//===----------------------------------------------------------------------===//
// Dense matrix MAC (MMAC), staging and commit
//===----------------------------------------------------------------------===//
//
// Peano orders staging writes, commits and MMACs through an inaccessible
// matrix memory; the MLIR ops keep unknown effects so generic transforms
// preserve that order too.

// Every op writing staging (za) or the active matrix (zb) must carry
// AIE4StagingWriter or AIE4MatrixCommit so code keeping a matrix resident can
// reject clobbers. Direct calls to the intrinsics are classified by name in
// AIE4MatrixState.h; add a new op's intrinsic there for a precise effect.
def AIE4StagingWriter : NativeOpTrait<"AIE4StagingWriter"> {
  let cppNamespace = "::xilinx::xllvm";
}
def AIE4MatrixCommit : NativeOpTrait<"AIE4MatrixCommit"> {
  let cppNamespace = "::xilinx::xllvm";
}
def AIE4MatrixReader : NativeOpTrait<"AIE4MatrixReader"> {
  let cppNamespace = "::xilinx::xllvm";
}

// Integer MMAC precision occupies conf bit 3; bit 4 is not part of it.
def AIE4_MmacIntPrecision_Int4 : I32EnumAttrCase<"Int4x4", 0, "int4x4">;
def AIE4_MmacIntPrecision_Int8 : I32EnumAttrCase<"Int8x8", 1, "int8x8">;

def AIE4_MmacIntPrecision
    : I32EnumAttr<"AIE4MmacIntPrecision",
                  "AIE4 dense integer MMAC precision (conf bit 3)",
                  [AIE4_MmacIntPrecision_Int4, AIE4_MmacIntPrecision_Int8]> {
  let cppNamespace = "::xilinx::xllvm";
}

// Value 3 is undefined.
def AIE4_MmacFp8EMode_All : I32EnumAttrCase<"All", 0, "all">;
def AIE4_MmacFp8EMode_Xpnd8x8
    : I32EnumAttrCase<"Expand8x8", 1, "expand_8x8_8x8">;
def AIE4_MmacFp8EMode_Convo : I32EnumAttrCase<"ExpandConvo", 2, "expand_convo">;

def AIE4_MmacFp8EMode
    : I32EnumAttr<"AIE4MmacFp8EMode",
                  "AIE4 fp8 MMAC X-operand NaN processing (conf bits 11:10)",
                  [AIE4_MmacFp8EMode_All, AIE4_MmacFp8EMode_Xpnd8x8,
                   AIE4_MmacFp8EMode_Convo]> {
  let cppNamespace = "::xilinx::xllvm";
}

// crIntMMode bit 0 selects signed; bit 1 selects int8/bf16 (set) or int4.
def AIE4_IntMMode_UInt4 : I32EnumAttrCase<"UInt4", 0, "uint4">;
def AIE4_IntMMode_Int4 : I32EnumAttrCase<"Int4", 1, "int4">;
def AIE4_IntMMode_UInt8 : I32EnumAttrCase<"UInt8", 2, "uint8">;
def AIE4_IntMMode_Int8 : I32EnumAttrCase<"Int8", 3, "int8">;

def AIE4_IntMMode
    : I32EnumAttr<"AIE4IntMMode",
                  "AIE4 integer staging mode written to crIntMMode",
                  [AIE4_IntMMode_UInt4, AIE4_IntMMode_Int4, AIE4_IntMMode_UInt8,
                   AIE4_IntMMode_Int8]> {
  let cppNamespace = "::xilinx::xllvm";
}

// 1x32 row times the 32x64 matrix; AIE4b only.
def MmacBf16I512Acc2048AIE4IntrOp
    : AIEVec4_IntrOp<
          "bf16.I512.ACC2048.mmac",
          [AIE4MatrixReader,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [64], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [F32]>:$acc,
          FixedVectorOfRankAndLengthAndType<[1], [32], [BF16]>:$lhs,
          UnitAttr:$zeroAcc)> {
  let summary = "AIE4 dense bf16 matrix MAC, one row (mmac.f ... zb)";
  let description = [{
    `acc + lhs x B`, where B is the committed bf16 matrix. With `zeroAcc`,
    the hardware replaces `acc` by zeros. Commit B with
    `staging.to.matrix.I32768`.
  }];
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.bf16.I512.ACC2048.mmac",
                      op.getZeroAcc() ? 1u : 0u);
    (void) inst;
    $res = inst;
  }];
}

// int8x8: 1x64 row, 64x64 matrix. int4x4: 1x128 row of packed nibbles,
// 128x64 matrix.
def MmacI512Acc2048AIE4IntrOp
    : AIEVec4_IntrOp<
          "I512.ACC2048.mmac",
          [AIE4MatrixReader,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>:$acc,
          FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>:$lhs,
          UnitAttr:$zeroAcc, AIE4_MmacIntPrecision:$bmode,
          AIE4_OperandSign:$xSign, AIE4_OperandSign:$zSign)> {
  let summary = "AIE4 dense integer matrix MAC, one row (mmac.i ... zb)";
  let description = [{
    `acc + lhs x B` in i32 lanes. `xSign` is the activation signedness (conf
    bit 9) and `zSign` the matrix signedness (bit 8). For int4, `zSign` must
    match the crIntMMode used to stage B.
  }];
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I512.ACC2048.mmac",
                      ::xilinx::xllvm::encodeAIE4MmacIntConf(
                          op.getZeroAcc(), op.getBmode(), op.getXSign(),
                          op.getZSign()));
    (void) inst;
    $res = inst;
  }];
}

def MmacI512Acc2048DynConfAIE4IntrOp
    : AIEVec4_IntrOp<
          "I512.ACC2048.mmac.dyn_conf",
          [AIE4MatrixReader,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [I32]>:$acc,
          FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>:$lhs, I32:$conf)> {
  let summary = "AIE4 dense integer matrix MAC with a dynamic conf word";
  let description = [{
    Uses the same intrinsic as `intr.aie4.I512.ACC2048.mmac`, with an unchecked
    SSA `conf` operand for runtime choices such as zeroing the first K-tile.
    Only int8x8/int4x4 configurations are supported: bit 0 zero_acc, bit 3
    bmode, bit 8 zSign and bit 9 xSign; other bits must be zero.
    See `encodeAIE4MmacIntConf` for constant configurations.
  }];
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createExternalLLVMIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.I512.ACC2048.mmac");
    (void) inst;
    $res = inst;
  }];
}

def MmacFp8I512Acc2048AIE4IntrOp
    : AIEVec4_IntrOp<
          "fp8.I512.ACC2048.mmac",
          [AIE4MatrixReader,
           TypeIs<"res", FixedVectorOfRankAndLengthAndType<[1], [64], [F32]>>]>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [F32]>:$acc,
          FixedVectorOfRankAndLengthAndType<[1], [64], [I8]>:$lhs,
          UnitAttr:$zeroAcc, AIE4_MmacFp8EMode:$emode)> {
  let summary = "AIE4 dense fp8 matrix MAC, one row (mmac.f ... f_zb)";
  let description = [{
    `acc + lhs x B` in f32 lanes, where `lhs` holds 64 fp8 (E4M3) values as
    bytes and B is the committed fp8 matrix. Commit B with
    `staging.to.matrix.FP32768`. With `zeroAcc`, the hardware replaces `acc`
    by zeros. `emode = all` (0) propagates a NaN in any of the 64 lhs
    elements to every output lane and is the mode for dense matrix
    multiplication. `expand_8x8_8x8` (1) and `expand_convo` (2) group NaN
    propagation according to their respective expansion layouts.
  }];
  let llvmBuilder = [{
    auto *inst = ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder,
                      moduleTranslation, &opInst,
                      "llvm.aie4.fp8.I512.ACC2048.mmac",
                      ::xilinx::xllvm::encodeAIE4MmacFp8Conf(
                          op.getZeroAcc(), op.getEmode()));
    (void) inst;
    $res = inst;
  }];
}

def InsertStagingBf16I1024AIE4IntrOp
    : AIEVec4_IntrOp<"insert.staging.bf16.I1024", [AIE4StagingWriter],
                     /*numResults=*/0>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [64], [BF16]>:$src,
          I32:$index)> {
  let summary =
      "AIE4 insert a 1024-bit bf16 chunk into matrix staging (vmov za[i], y)";
  let description = [{
    Writes 64 bf16 values (two 512-bit B columns) to staging chunk `index`
    (0..31). The translation passes crIntMMode = 2.
  }];
  let llvmBuilder = [{
    ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder, moduleTranslation,
        &opInst, "llvm.aie4.insert.staging.bf16.I1024",
        ::xilinx::xllvm::kAIE4IntMModeBf16);
  }];
}

def InsertStagingIntI1024AIE4IntrOp
    : AIEVec4_IntrOp<"insert.staging.int.I1024", [AIE4StagingWriter],
                     /*numResults=*/0>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [128], [I8]>:$src,
          I32:$index, AIE4_IntMMode:$mode)> {
  let summary = "AIE4 insert a 1024-bit integer chunk into matrix staging "
                "(vmov za[i], y)";
  let description = [{
    Writes 128 bytes (two 512-bit B columns) to staging chunk `index`
    (0..31) after setting crIntMMode to `mode`. int4 data is packed two
    nibbles per byte and converted from two's complement to sign/magnitude
    when `mode` is `int4`.
  }];
  let llvmBuilder = [{
    ::xilinx::xllvm::createAIE4ConfIntrinsicCall(builder, moduleTranslation,
        &opInst, "llvm.aie4.insert.staging.int.I1024",
        static_cast<uint32_t>(op.getMode()));
  }];
}

def InsertStagingFp8I1024AIE4IntrOp
    : AIEVec4_IntrOp<"insert.staging.fp8.I1024", [AIE4StagingWriter],
                     /*numResults=*/0>,
      Arguments<(ins FixedVectorOfRankAndLengthAndType<[1], [128], [I8]>:$src,
          I32:$index)> {
  let summary =
      "AIE4 insert a 1024-bit fp8 chunk into matrix staging (vmov f_za[i], y)";
  let description = [{
    Writes 128 fp8 (E4M3) values, carried as bytes, to chunk `index`
    (0..31) of the fp8 staging matrix `f_za`. crIntMMode is not used.
  }];
  let llvmBuilder = [{
    ::xilinx::xllvm::createExternalLLVMIntrinsicCall(builder,
        moduleTranslation, &opInst, "llvm.aie4.insert.staging.fp8.I1024");
  }];
}

// I32768 commits int8/bf16, I4.I32768 int4 and FP32768 fp8 staging.
class AIE4StagingToMatrixIntrOp<string mnemonic, string asm>
    : AIEVec4_IntrOp<mnemonic, [AIE4MatrixCommit],
                     /*numResults=*/0> {
  let summary = "AIE4 commit staging to the active matrix ("#asm#")";
  let description = [{
    Copies the whole staging matrix to the active matrix read by the MMACs.
    A dense tile writes all 32 staging chunks before the commit.
  }];
  let llvmBuilder = [{
    ::xilinx::xllvm::createExternalLLVMIntrinsicCall(builder,
        moduleTranslation, &opInst, "llvm.aie4.}]#mnemonic#[{");
  }];
}

def StagingToMatrixI32768AIE4IntrOp
    : AIE4StagingToMatrixIntrOp<"staging.to.matrix.I32768", "vmov zb, za">;
def StagingToMatrixI4I32768AIE4IntrOp
    : AIE4StagingToMatrixIntrOp<"staging.to.matrix.I4.I32768",
                                "vmov i4_zb, i4_za">;
def StagingToMatrixFP32768AIE4IntrOp
    : AIE4StagingToMatrixIntrOp<"staging.to.matrix.FP32768", "vmov f_zb, f_za">;

#endif // AIE_DIALECT_XLLVM_IR_XLLVMAIE4INTROPS_TD
