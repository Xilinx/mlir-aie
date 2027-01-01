//===- XLLVMAIE2IntrOps.td - XLLVM AIE2 intr. op defs. ----*- tablegen -*-====//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Defines external LLVM (XLLVM) intrinsic operations for AIE2 devices.
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_XLLVM_IR_XLLVMAIE2INTROPS_TD
#define AIE_DIALECT_XLLVM_IR_XLLVMAIE2INTROPS_TD

include "aie/Dialect/XLLVM/IR/XLLVM.td"
include "aie/Dialect/XLLVM/IR/XLLVMTypeConstraints.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Parameterized base class for AIE vector intrinsic operations
// This allows creating operations for different architectures (aie2, aie2p,
// etc.)
class AIEVecIntrOpBase<string archName, string mnemonic,
                       list<Trait> traits = [], int numResults = 1>
    : ExtIntrOpBase</*opName =*/"intr."#archName#"."#mnemonic,
                    /*enumName =*/archName#"."#mnemonic, traits, numResults>;

// For AIE2 only
class AIEVec2_IntrOp<string mnemonic, list<Trait> traits = [],
                     int numResults = 1>
    : AIEVecIntrOpBase<"aie2", mnemonic, traits, numResults>;

// For AIE2p only
class AIEVec2p_IntrOp<string mnemonic, list<Trait> traits = [],
                      int numResults = 1>
    : AIEVecIntrOpBase<"aie2p", mnemonic, traits, numResults>;

// TODO: Find better names for these

class AIE2BF16MACConf : Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
                            VectorOfLengthAndType<[32], [BF16]>:$rhs,
                            VectorOfLengthAndType<[8], [I64]>:$acc, I32:$conf)>;

class AIE2I8MinMaxElem : Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
                             VectorOfLengthAndType<[64], [I8]>:$rhs, I32:$cmp)>;

class AIE2I16MinMaxElem
    : Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$lhs,
          VectorOfLengthAndType<[32], [I16]>:$rhs, I32:$cmp)>;

class AIE2I32MinMaxElem
    : Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$cmp)>;

class AIE2BF16MinMaxElem
    : Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs)>;

// ----- MAC -----

def MacConfAcc32IntrOp
    : AIEVec2_IntrOp<"I512.I512.ACC1024.acc32.mac.conf",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs,
          VectorOfLengthAndType<[16], [I64]>:$acc, I32:$conf)>;

def MacConfAcc64IntrOp
    : AIEVec2_IntrOp<"I512.I512.ACC1024.acc64.mac.conf",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs,
          VectorOfLengthAndType<[16], [I64]>:$acc, I32:$conf)>;

def MacConfBF16IntrOp
    : AIEVec2_IntrOp<
          "bf.mac16.conf", [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      AIE2BF16MACConf;

def MacConfBF16I1024ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I1024.I1024.ACC2048.bf.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [BF16]>:$lhs,
          VectorOfLengthAndType<[64], [BF16]>:$rhs,
          VectorOfLengthAndType<[64], [F32]>:$acc, I32:$conf)>;

def MscConfBF16I1024ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I1024.I1024.ACC2048.bf.msc.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [BF16]>:$lhs,
          VectorOfLengthAndType<[64], [BF16]>:$rhs,
          VectorOfLengthAndType<[64], [F32]>:$acc, I32:$conf)>;

def MacConfBF16I512ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC2048.bf.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs,
          VectorOfLengthAndType<[64], [F32]>:$acc, I32:$conf)>;

def MacConfBF16I512ACC1024AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC1024.bf.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs,
          VectorOfLengthAndType<[32], [F32]>:$acc, I32:$conf)>;

def MscConfBF16I512ACC1024AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC1024.bf.msc.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs,
          VectorOfLengthAndType<[32], [F32]>:$acc, I32:$conf)>;

def MacConfBF16I512ACC512AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC512.bf.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs,
          VectorOfLengthAndType<[16], [F32]>:$acc, I32:$conf)>;

def MscConfBF16I512ACC512AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC512.bf.msc.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs,
          VectorOfLengthAndType<[16], [F32]>:$acc, I32:$conf)>;

def MacConfI512ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC2048.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[32], [I16]>:$rhs,
          VectorOfLengthAndType<[32], [I64]>:$acc, I32:$conf)>;

def MacConfI1024ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I1024.I1024.ACC2048.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I32]>:$lhs,
          VectorOfLengthAndType<[64], [I16]>:$rhs,
          VectorOfLengthAndType<[32], [I64]>:$acc, I32:$conf)>;

def MacConfBFP576ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"BFP576.BFP576.ACC2048.mac.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs_data,
          VectorOfLengthAndType<[8], [I8]>:$lhs_exp,
          VectorOfLengthAndType<[64], [I8]>:$rhs_data,
          VectorOfLengthAndType<[8], [I8]>:$rhs_exp,
          VectorOfLengthAndType<[64], [I32]>:$acc, I32:$conf)>;

// ----- MSC -----

def MscConfBF16IntrOp
    : AIEVec2_IntrOp<
          "bf.msc16.conf", [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      AIE2BF16MACConf;

// ----- MUL -----

def MulConfAcc32IntrOp
    : AIEVec2_IntrOp<"I512.I512.acc32.mul.conf",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$conf)>;

def MulConfAcc64IntrOp
    : AIEVec2_IntrOp<"I512.I512.acc64.mul.conf",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$conf)>;

def MulConfBF16IntrOp
    : AIEVec2_IntrOp<
          "bf.mul16.conf", [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs, I32:$conf)>;

def MulConfBF16I512ACC512AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC512.bf.mul.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs, I32:$conf)>;

def MulConfBF16I512ACC1024AIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.I512.ACC1024.bf.mul.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs, I32:$conf)>;

def MulConfBF16I1024ACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"I1024.I1024.ACC2048.bf.mul.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [BF16]>:$lhs,
          VectorOfLengthAndType<[64], [BF16]>:$rhs, I32:$conf)>;

// ----- ADD -----

def AddAccFloatAIE2IntrOp
    : AIEVec2_IntrOp<
          "add.accfloat", [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$lhs,
          VectorOfLengthAndType<[8], [I64]>:$rhs, I32:$conf)>;

def AddACC2048AIE2pIntrOp
    : AIEVec2p_IntrOp<"ACC2048.add.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I64]>:$lhs,
          VectorOfLengthAndType<[32], [I64]>:$rhs, I32:$conf)>;

def AddACC2048AccFloatAIE2pIntrOp
    : AIEVec2p_IntrOp<"ACC2048.accfloat.add.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [F32]>:$lhs,
          VectorOfLengthAndType<[64], [F32]>:$rhs, I32:$conf)>;

// ----- SUB -----

def SubAccFloatAIE2IntrOp
    : AIEVec2_IntrOp<
          "sub.accfloat", [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$lhs,
          VectorOfLengthAndType<[8], [I64]>:$rhs, I32:$conf)>;

def SubACC2048AccFloatAIE2pIntrOp
    : AIEVec2p_IntrOp<"ACC2048.accfloat.sub.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [F32]>:$lhs,
          VectorOfLengthAndType<[64], [F32]>:$rhs, I32:$conf)>;

// ----- NEG -----

def NegACC512AccFloatAIE2IntrOp
    : AIEVec2_IntrOp<"ACC512.accfloat.neg.conf",
                     [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$source, I32:$conf)>;

def NegACC2048AccFloatAIE2pIntrOp
    : AIEVec2p_IntrOp<"ACC2048.accfloat.neg.conf",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [F32]>:$source, I32:$conf)>;

// ----- SET -----

def VectorSetI512I128IntrOp
    : AIEVec2_IntrOp<
          "set.I512.I128", [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[4], [I32]>:$src)>;

def VectorSetI512I256IntrOp
    : AIEVec2_IntrOp<
          "set.I512.I256", [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$src, I32:$pos)>;

def VectorSetBF512BF256IntrOp
    : AIEVec2_IntrOp<"set.bf512.bf256",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$src, I32:$pos)>;

// ----- SRS -----

def I256V16Acc32SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I256.v16.acc32.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I256V16Acc32SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I256.v16.acc32.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def I256V16Acc64SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I256.v16.acc64.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I256V16Acc64SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I256.v16.acc64.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I256V32Acc32SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I256.v32.acc32.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [I8]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I256V32Acc32SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I256.v32.acc32.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I8]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def I256V8Acc64SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I256.v8.acc64.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I256V8Acc64SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I256.v8.acc64.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I512V16Acc64SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I512.v16.acc64.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I512V16Acc64SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.v16.acc64.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I512V32Acc32SrsAIE2IntrOp
    : AIEVec2_IntrOp<"I512.v32.acc32.srs",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I512V32Acc32SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.v32.acc32.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def I512V32Acc64SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.v32.acc64.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I64]>:$src, I32:$shift,
          I32:$sign)>;

def I512V64Acc32SrsAIE2pIntrOp
    : AIEVec2p_IntrOp<"I512.v64.acc32.srs",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [I8]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def Vector16AccFloatToV16BF16AIE2IntrOp
    : AIEVec2_IntrOp<"v16accfloat.to.v16bf16",
                     [Pure,
                      TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I64]>:$src)>;

def Vector16AccFloatToV16BF16AIE2pIntrOp
    : AIEVec2p_IntrOp<"v16accfloat.to.v16bf16",
                      [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [F32]>:$src)>;

def Vector32AccFloatToV32BF16AIE2pIntrOp
    : AIEVec2p_IntrOp<"v32accfloat.to.v32bf16",
                      [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [F32]>:$src)>;

def Vector64AccFloatToV64BFP16EBS8AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "v64accfloat.to.v64bfp16ebs8",
          [Pure,
           TypeIs<"res", LLVM_StructOf<[VectorOfLengthAndType<[64], [I8]>,
                                        VectorOfLengthAndType<[8], [I8]>]>>],
          /*numResults=*/2>,
      Arguments<(ins VectorOfLengthAndType<[64], [F32]>:$src)>;

// ----- BROADCAST -----

def VectorBroadcastZeroAcc1024IntrOp
    : AIEVec2_IntrOp<"vbroadcast.zero.acc1024",
                     [Pure, TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>;

def VectorBroadcast8I512IntrOp
    : AIEVec2_IntrOp<"vbroadcast8.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[64], [I8]>>]>,
      Arguments<(ins I32:$src)>;

def VectorBroadcast16I512IntrOp
    : AIEVec2_IntrOp<"vbroadcast16.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      Arguments<(ins I32:$src)>;

def VectorBroadcast32I512IntrOp
    : AIEVec2_IntrOp<"vbroadcast32.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins I32:$src)>;

def VectorBroadcast16BF512IntrOp
    : AIEVec2_IntrOp<"vbroadcast16.bf512",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins BF16:$src)>;

// ----- EXT -----

def ExtI256I512IntrOp
    : AIEVec2_IntrOp<
          "ext.I256.I512", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$idx)>;

def ExtI512I1024IntrOp
    : AIEVec2_IntrOp<"ext.I512.I1024",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I32]>:$src, I32:$idx)>;

def ExtI256I1024IntrOp
    : AIEVec2_IntrOp<
          "ext.I256.I1024", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I32]>:$src, I32:$idx)>;

def ExtI128I512IntrOp
    : AIEVec2_IntrOp<"extract.I128.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[4], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src)>;

def ExtBF256BF512IntrOp
    : AIEVec2_IntrOp<"ext.bf256.bf512",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$src, I32:$idx)>;

// ----- CONCAT -----

def ConcatI512I256IntrOp
    : AIEVec2_IntrOp<"concat.I512.I256",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$lhs,
          VectorOfLengthAndType<[8], [I32]>:$rhs)>;

def ConcatI1024I256IntrOp
    : AIEVec2_IntrOp<"concat.I1024.I256",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$src0,
          VectorOfLengthAndType<[8], [I32]>:$src1,
          VectorOfLengthAndType<[8], [I32]>:$src2,
          VectorOfLengthAndType<[8], [I32]>:$src3)>;

def ConcatI1024I512IntrOp
    : AIEVec2_IntrOp<"concat.I1024.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs)>;

def ConcatBF512BF256IntrOp
    : AIEVec2_IntrOp<"concat.bf512.bf256",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$lhs,
          VectorOfLengthAndType<[16], [BF16]>:$rhs)>;

// ----- SHUFFLE -----

def VectorShuffleIntrOp
    : AIEVec2_IntrOp<
          "vshuffle", [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$mode)>;

def VectorShuffleAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vshuffle", [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$mode)>;

def VectorExtractBroadcast128I512AIE2pIntrOp
    : AIEVec2p_IntrOp<"vextract.broadcast128.I512",
                      [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$idx)>;

// ----- UNDEF -----

def UndefV16I32IntrOp
    : AIEVec2_IntrOp<
          "v16int32", [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>;

def V16BFloat16IntrOp
    : AIEVec2_IntrOp<
          "v16bfloat16", [Pure,
                          TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>;

// ----- UPD -----

def UpdBF512BF256IntrOp
    : AIEVec2_IntrOp<"upd.bf512.bf256",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$dst,
          VectorOfLengthAndType<[16], [BF16]>:$src, I32:$idx)>;

// ----- UPS -----

def Acc32V16I256UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc32.v16.I256.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V16I256UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc32.v16.I256.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V32I256UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc32.v32.I256.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I8]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V32I256UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc32.v32.I256.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I8]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V32I512UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc32.v32.I512.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V32I512UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc32.v32.I512.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc32V64I512UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc32.v64.I512.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V16I256UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc64.v16.I256.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V16I256UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc64.v16.I256.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V16I512UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc64.v16.I512.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V16I512UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc64.v16.I512.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V32I512UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc64.v32.I512.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V8I256UpsAIE2IntrOp
    : AIEVec2_IntrOp<"acc64.v8.I256.ups",
                     [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def Acc64V8I256UpsAIE2pIntrOp
    : AIEVec2p_IntrOp<"acc64.v8.I256.ups",
                      [TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$src, I32:$shift,
          I32:$sign)>;

def Vector16BF16ToV16AccFloatAIE2IntrOp
    : AIEVec2_IntrOp<"v16bf16.to.v16accfloat",
                     [Pure, TypeIs<"res", VectorOfLengthAndType<[8], [I64]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$src)>;

def Vector16BF16ToV16AccFloatAIE2pIntrOp
    : AIEVec2p_IntrOp<"v16bf16.to.v16accfloat",
                      [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[16], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$src)>;

// bf16 to i32 scaled by 2^shift; reads the rounding mode.
def Vector16BF16ToV16I32AIE2pIntrOp
    : AIEVec2p_IntrOp<"v16bf16.to.v16i32",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [BF16]>:$src, I32:$shift)>;

// ----- PARALLEL LOOKUP -----
// Each takes eight addresses and loads the lo or hi half of the 4x64-bit
// parallel lookup the lanes address.

def Load4x64LoAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x64.lo", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

def Load4x64HiAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x64.hi", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

// As load.4x64.lo / hi, for a table of 32-bit entries.
def Load4x32LoAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x32.lo", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

def Load4x32HiAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x32.hi", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

// As load.4x64.lo / hi, for a table of 16-bit entries.
def Load4x16LoAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x16.lo", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

def Load4x16HiAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "load.4x16.hi", [TypeIs<"res", VectorOfLengthAndType<[8], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[8], [I32]>:$ptrs)>;

def Vector32BF16ToV32AccFloatAIE2pIntrOp
    : AIEVec2p_IntrOp<"v32bf16.to.v32accfloat",
                      [Pure,
                       TypeIs<"res", VectorOfLengthAndType<[32], [F32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$src)>;

// ----- EXP2 -----

def Exp2AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "exp2", [TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [F32]>:$src)>;

// ----- TANH -----

def TanhAIE2pIntrOp
    : AIEVec2p_IntrOp<
          "tanh", [TypeIs<"res", VectorOfLengthAndType<[16], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [F32]>:$src)>;

// ----- INVSQRT (Reciprocal Square Root) -----

def InvsqrtAIE2pIntrOp : AIEVec2p_IntrOp<"invsqrt", [Pure, TypeIs<"res", F32>]>,
                         Arguments<(ins F32:$src)>;

// ----- SQRTF (Square Root) -----

def SqrtfAIE2pIntrOp : AIEVec2p_IntrOp<"sqrtf", [Pure, TypeIs<"res", F32>]>,
                       Arguments<(ins F32:$src)>;

// ----- INV (Reciprocal) -----

def InvAIE2pIntrOp : AIEVec2p_IntrOp<"inv", [Pure, TypeIs<"res", F32>]>,
                     Arguments<(ins F32:$src)>;

// ----- SHIFT -----

def VectorShiftI512I512IntrOp
    : AIEVec2_IntrOp<"vshift.I512.I512",
                     [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$step, I32:$shift)>;

def VectorShiftBF512BF512IntrOp
    : AIEVec2_IntrOp<"vshift.bf512.bf512",
                     [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs, I32:$step, I32:$shift)>;

def VectorShiftI512I512AIE2pIntrOp
    : AIEVec2p_IntrOp<"vshift.I512.I512",
                      [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
          VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$step, I32:$shift)>;

def VectorShiftBF512BF512AIE2pIntrOp
    : AIEVec2p_IntrOp<"vshift.bf512.bf512",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [BF16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [BF16]>:$lhs,
          VectorOfLengthAndType<[32], [BF16]>:$rhs, I32:$step, I32:$shift)>;

// ----- EXTRACT ELEMENT -----

def VectorExtractElem8I512IntrOp
    : AIEVec2_IntrOp<"vextract.elem8.I512", [TypeIs<"res", I32>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$src, I32:$idx,
          I32:$sign)>;

def VectorExtractElem16I512IntrOp
    : AIEVec2_IntrOp<"vextract.elem16.I512", [TypeIs<"res", I32>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$src, I32:$idx,
          I32:$sign)>;

def VectorExtractElem32I512IntrOp
    : AIEVec2_IntrOp<"vextract.elem32.I512", [TypeIs<"res", I32>]>,
      Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$src, I32:$idx,
          I32:$sign)>;

// ----- MAX ELEMENT -----

def VectorMaxLt8IntrOp
    : AIEVec2_IntrOp<
          "vmax.lt8",
          [TypeIs<"res", LLVM_StructOf<[VectorOfLengthAndType<[64], [I8]>,
                                        VectorOfLengthAndType<[2], [I32]>]>>],
          /*numResults=*/2>,
      AIE2I8MinMaxElem;

def VectorMaxLt16IntrOp
    : AIEVec2_IntrOp<
          "vmax.lt16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [I16]>, I32]>>],
          /*numResults=*/2>,
      AIE2I16MinMaxElem;

def VectorMaxLt32IntrOp
    : AIEVec2_IntrOp<
          "vmax.lt32",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[16], [I32]>, I32]>>],
          /*numResults=*/2>,
      AIE2I32MinMaxElem;

def VectorMaxLtBf16IntrOp
    : AIEVec2_IntrOp<
          "vmax.ltbf16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [BF16]>, I32]>>],
          /*numResults=*/2>,
      AIE2BF16MinMaxElem;

def VectorMaxLt8AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmax.lt8",
          [TypeIs<"res", LLVM_StructOf<[VectorOfLengthAndType<[64], [I8]>,
                                        VectorOfLengthAndType<[2], [I32]>]>>],
          /*numResults=*/2>,
      AIE2I8MinMaxElem;

def VectorMaxLt16AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmax.lt16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [I16]>, I32]>>],
          /*numResults=*/2>,
      AIE2I16MinMaxElem;

def VectorMaxLt32AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmax.lt32",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[16], [I32]>, I32]>>],
          /*numResults=*/2>,
      AIE2I32MinMaxElem;

def VectorMaxLtBf16AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmax.ltbf16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [BF16]>, I32]>>],
          /*numResults=*/2>,
      AIE2BF16MinMaxElem;

// ----- MIN ELEMENT -----

def VectorMinGe8IntrOp
    : AIEVec2_IntrOp<
          "vmin.ge8",
          [TypeIs<"res", LLVM_StructOf<[VectorOfLengthAndType<[64], [I8]>,
                                        VectorOfLengthAndType<[2], [I32]>]>>],
          /*numResults=*/2>,
      AIE2I8MinMaxElem;

def VectorMinGe16IntrOp
    : AIEVec2_IntrOp<
          "vmin.ge16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [I16]>, I32]>>],
          /*numResults=*/2>,
      AIE2I16MinMaxElem;

def VectorMinGe32IntrOp
    : AIEVec2_IntrOp<
          "vmin.ge32",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[16], [I32]>, I32]>>],
          /*numResults=*/2>,
      AIE2I32MinMaxElem;

def VectorMinGeBf16IntrOp
    : AIEVec2_IntrOp<
          "vmin.gebf16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [BF16]>, I32]>>],
          /*numResults=*/2>,
      AIE2BF16MinMaxElem;

def VectorMinGe8AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmin.ge8",
          [TypeIs<"res", LLVM_StructOf<[VectorOfLengthAndType<[64], [I8]>,
                                        VectorOfLengthAndType<[2], [I32]>]>>],
          /*numResults=*/2>,
      AIE2I8MinMaxElem;

def VectorMinGe16AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmin.ge16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [I16]>, I32]>>],
          /*numResults=*/2>,
      AIE2I16MinMaxElem;

def VectorMinGe32AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmin.ge32",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[16], [I32]>, I32]>>],
          /*numResults=*/2>,
      AIE2I32MinMaxElem;

def VectorMinGeBf16AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vmin.gebf16",
          [TypeIs<"res",
                  LLVM_StructOf<[VectorOfLengthAndType<[32], [BF16]>, I32]>>],
          /*numResults=*/2>,
      AIE2BF16MinMaxElem;

// ----- VECTOR SELECT -----

class AIE2I8SelElem : Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$lhs,
                          VectorOfLengthAndType<[64], [I8]>:$rhs,
                          VectorOfLengthAndType<[2], [I32]>:$sel)>;

class AIE2I16SelElem : Arguments<(ins VectorOfLengthAndType<[32], [I16]>:$lhs,
                           VectorOfLengthAndType<[32], [I16]>:$rhs, I32:$sel)>;

class AIE2I32SelElem : Arguments<(ins VectorOfLengthAndType<[16], [I32]>:$lhs,
                           VectorOfLengthAndType<[16], [I32]>:$rhs, I32:$sel)>;

def VectorSel8IntrOp
    : AIEVec2_IntrOp<
          "vsel8", [TypeIs<"res", VectorOfLengthAndType<[64], [I8]>>]>,
      AIE2I8SelElem;

def VectorSel16IntrOp
    : AIEVec2_IntrOp<
          "vsel16", [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      AIE2I16SelElem;

def VectorSel32IntrOp
    : AIEVec2_IntrOp<
          "vsel32", [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      AIE2I32SelElem;

def VectorSel8AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vsel8", [TypeIs<"res", VectorOfLengthAndType<[64], [I8]>>]>,
      AIE2I8SelElem;

def VectorSel16AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vsel16", [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      AIE2I16SelElem;

def VectorSel32AIE2pIntrOp
    : AIEVec2p_IntrOp<
          "vsel32", [TypeIs<"res", VectorOfLengthAndType<[16], [I32]>>]>,
      AIE2I32SelElem;

// AIE2P int4-unpack intrinsics: take a 32xi8 (= 64 packed nibbles) and
// produce 64xi8 (one full int8 per nibble). The i32 `sign` argument
// selects unsigned (0) vs signed (1) interpretation of the nibbles.
// Maps to llvm.aie2p.unpack.I512.I8.I4 / llvm.aie2p.unpack.I1024.I8.I4.
def UnpackI512I8I4AIE2pIntrOp
    : AIEVec2p_IntrOp<"unpack.I512.I8.I4",
                      [TypeIs<"res", VectorOfLengthAndType<[64], [I8]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I8]>:$src, I32:$sign)>;

// AIE2P int8-unpack: 32xi8 to 32xi16, the i32 `sign` as above.
def UnpackI512I16I8AIE2pIntrOp
    : AIEVec2p_IntrOp<"unpack.I512.I16.I8",
                      [TypeIs<"res", VectorOfLengthAndType<[32], [I16]>>]>,
      Arguments<(ins VectorOfLengthAndType<[32], [I8]>:$src, I32:$sign)>;

def UnpackI1024I8I4AIE2pIntrOp
    : AIEVec2p_IntrOp<"unpack.I1024.I8.I4",
                      [TypeIs<"res", VectorOfLengthAndType<[128], [I8]>>]>,
      Arguments<(ins VectorOfLengthAndType<[64], [I8]>:$src, I32:$sign)>;

// ----- BLOCK-VECTOR LOAD AND STORE FIFOS -----
// Each intrinsic returns the updated FIFO state { ptr, state, count }, which
// the next intrinsic on the same FIFO takes. The pop also returns the
// block's mantissas and exponents.

def FifoStPushBFP576AIE2pIntrOp
    : AIEVec2p_IntrOp<"fifo.st.push.576.bfp16.p0.p0">,
      Arguments<(ins LLVM_AnyPointer:$ptr,
          VectorOfLengthAndType<[64], [I8]>:$mantissas,
          VectorOfLengthAndType<[8], [I8]>:$exponents,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count)>;

def FifoStFlushAIE2pIntrOp
    : AIEVec2p_IntrOp<"fifo.st.flush.p0.p0">,
      Arguments<(ins LLVM_AnyPointer:$ptr,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count)>;

def FifoLdFillAIE2pIntrOp
    : AIEVec2p_IntrOp<"fifo.ld.fill.p0.p0">,
      Arguments<(ins LLVM_AnyPointer:$ptr,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count)>;

def FifoLdPopBFP576AIE2pIntrOp
    : AIEVec2p_IntrOp<"fifo.ld.pop.576.bfp16.p0.p0">,
      Arguments<(ins LLVM_AnyPointer:$ptr,
          VectorOfLengthAndType<[32], [I32]>:$state, I32:$count)>;

#endif // AIE_DIALECT_XLLVM_IR_XLLVMAIE2INTROPS_TD
