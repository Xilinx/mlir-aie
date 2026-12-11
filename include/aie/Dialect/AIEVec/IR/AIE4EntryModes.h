//===- AIE4EntryModes.h - AIE4 core-entry mode helpers ----------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AIE4 mode-register helpers shared by core lowering and AIEVec-to-LLVM
// lowering. The mode convention is explained in AIECoreToStandard.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_IR_AIE4ENTRYMODES_H
#define AIE_DIALECT_AIEVEC_IR_AIE4ENTRYMODES_H

#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <optional>
#include <string>

namespace xilinx::aievec {

// Control-register ids taken by llvm.aie4.set.ctrl.reg / get.ctrl.reg.
inline constexpr int32_t kAIE4CrVecSat = 23;
inline constexpr int32_t kAIE4CrVecRnd = 24;
inline constexpr int32_t kAIE4CrFPConvSat = 44;
inline constexpr int32_t kAIE4CrSat = 45;
inline constexpr int32_t kAIE4CrRnd = 46;
inline constexpr int32_t kAIE4CrFPOrder = 47;

// The core-entry mode values.
inline constexpr int32_t kAIE4DefaultVecRnd =
    static_cast<int32_t>(AIE4RoundingMode::ConvEven);
inline constexpr int32_t kAIE4DefaultRnd =
    static_cast<int32_t>(AIE4RoundingMode::ConvEven);
inline constexpr int32_t kAIE4DefaultSat =
    static_cast<int32_t>(AIE4SaturationMode::Truncate);
inline constexpr int32_t kAIE4DefaultVecSat = 0;
inline constexpr int32_t kAIE4DefaultFPOrder = 0;
inline constexpr int32_t kAIE4DefaultFPConvSat = 0;

/// Function attribute: the crRnd ("rnd") and crSat ("sat") values that hold
/// at entry on every path from an AIE4 core. Core lowering sets it only when
/// nothing the core reaches may write them, so they hold at each op too.
inline constexpr llvm::StringLiteral kAIE4EntryModesAttr = "aie4.entry_modes";

inline std::string describeAIE4Rnd(int32_t mode) {
  return ("crRnd = " + llvm::Twine(mode) + " (" +
          stringifyAIE4RoundingMode(static_cast<AIE4RoundingMode>(mode)) + ")")
      .str();
}

inline std::string describeAIE4Sat(int32_t mode) {
  return ("crSat = " + llvm::Twine(mode) + " (" +
          stringifyAIE4SaturationMode(static_cast<AIE4SaturationMode>(mode)) +
          ")")
      .str();
}

/// Whether `op` needs crRnd = 12 (round to nearest even): Peano computes its
/// bf16/f16 result in f32 or integers and narrows with a crRnd-reading VCONV.
inline bool isGenericAIE4RndReader(mlir::Operation *op) {
  if (op->getNumResults() == 0)
    return false;
  mlir::Type elemTy = mlir::getElementTypeOrSelf(op->getResult(0).getType());
  if (!elemTy.isBF16() && !elemTy.isF16())
    return false;
  if (llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp,
                mlir::arith::DivFOp, mlir::arith::RemFOp, mlir::arith::SIToFPOp,
                mlir::arith::UIToFPOp, mlir::arith::TruncFOp,
                mlir::vector::FMAOp, mlir::vector::ReductionOp,
                mlir::vector::MultiDimReductionOp, mlir::vector::ContractionOp,
                mlir::vector::OuterProductOp, mlir::vector::ScanOp>(op))
    return true;
  return llvm::isa<mlir::math::MathDialect>(op->getDialect()) &&
         !llvm::isa<mlir::math::AbsFOp, mlir::math::CopySignOp>(op);
}

/// The crRnd value `op` states, if any. A narrowing arith.truncf that names
/// to_nearest_even states crRnd = 12; without a rounding mode, its runtime
/// rounding is the target's.
inline std::optional<int32_t> getAIE4StatedRnd(mlir::Operation *op) {
  std::optional<AIE4RoundingMode> mode;
  if (auto srs = llvm::dyn_cast<AIE4SRSOp>(op))
    mode = srs.getRounding();
  else if (auto conv = llvm::dyn_cast<AIE4ConvF32I32Op>(op))
    mode = conv.getRounding();
  else if (auto trunc = llvm::dyn_cast<mlir::arith::TruncFOp>(op))
    if (trunc.getRoundingmode() == mlir::arith::RoundingMode::to_nearest_even &&
        isGenericAIE4RndReader(op))
      mode = AIE4RoundingMode::ConvEven;
  if (!mode)
    return std::nullopt;
  return static_cast<int32_t>(*mode);
}

/// The crSat value `op` states, if any.
inline std::optional<int32_t> getAIE4StatedSat(mlir::Operation *op) {
  if (auto srs = llvm::dyn_cast<AIE4SRSOp>(op))
    if (std::optional<AIE4SaturationMode> mode = srs.getSaturation())
      return static_cast<int32_t>(*mode);
  return std::nullopt;
}

inline bool statesAIE4Modes(mlir::Operation *op) {
  return getAIE4StatedRnd(op) || getAIE4StatedSat(op);
}

/// Whether `op` converts float to signed int. The conversion saturates to the
/// symmetric bound when crSat bit 1 is set, clipping the in-range -2^31.
inline bool isSignedAIE4FloatToInt(mlir::Operation *op) {
  auto conv = llvm::dyn_cast<AIE4ConvF32I32Op>(op);
  return conv && conv.getIsSigned();
}

/// Whether `op` may write crRnd or crSat: inline asm, or set.ctrl.reg of those
/// or an unknown register. Calls are excluded, as on AIE2: a callee that
/// changes the modes without restoring them changes them for its caller.
inline bool mayWriteAIE4Modes(mlir::Operation *op) {
  if (llvm::isa<mlir::LLVM::InlineAsmOp>(op))
    return true;
  mlir::Value reg;
  if (auto call = llvm::dyn_cast<mlir::func::CallOp>(op)) {
    if (call.getCallee() == "llvm.aie4.set.ctrl.reg" &&
        call.getNumOperands() == 2)
      reg = call.getOperand(0);
  } else if (auto call = llvm::dyn_cast<mlir::LLVM::CallOp>(op)) {
    if (call.getCallee() == "llvm.aie4.set.ctrl.reg" &&
        call.getNumOperands() == 2)
      reg = call.getOperand(0);
  } else if (auto call = llvm::dyn_cast<mlir::LLVM::CallIntrinsicOp>(op)) {
    if (call.getIntrin() == "llvm.aie4.set.ctrl.reg" &&
        call.getNumOperands() == 2)
      reg = call.getOperand(0);
  }
  if (!reg)
    return false;
  llvm::APInt id;
  if (!mlir::matchPattern(reg, mlir::m_ConstantInt(&id)))
    return true;
  return id == kAIE4CrRnd || id == kAIE4CrSat;
}

/// Visit `root` and each func.func or llvm.func body it transitively calls,
/// once each.
inline void walkAIE4ModesAndCallees(
    mlir::Operation *root,
    llvm::function_ref<mlir::WalkResult(mlir::Operation *)> fn) {
  llvm::SmallVector<mlir::Operation *> worklist{root};
  llvm::SmallPtrSet<mlir::Operation *, 8> visited{root};
  auto visit = [&](mlir::Operation *callee) {
    if (callee && visited.insert(callee).second)
      worklist.push_back(callee);
  };
  while (!worklist.empty()) {
    mlir::Operation *body = worklist.pop_back_val();
    mlir::WalkResult r =
        body->walk([&](mlir::Operation *op) -> mlir::WalkResult {
          if (auto call = llvm::dyn_cast<mlir::func::CallOp>(op)) {
            auto callee =
                mlir::SymbolTable::lookupNearestSymbolFrom<mlir::func::FuncOp>(
                    call, call.getCalleeAttr());
            if (callee && !callee.isExternal())
              visit(callee);
          } else if (auto call = llvm::dyn_cast<mlir::LLVM::CallOp>(op)) {
            if (auto symbol = call.getCalleeAttr()) {
              auto callee = mlir::SymbolTable::lookupNearestSymbolFrom<
                  mlir::LLVM::LLVMFuncOp>(call, symbol);
              if (callee && !callee.isExternal())
                visit(callee);
            }
          }
          return fn(op);
        });
    if (r.wasInterrupted())
      return;
  }
}

} // namespace xilinx::aievec

#endif // AIE_DIALECT_AIEVEC_IR_AIE4ENTRYMODES_H
