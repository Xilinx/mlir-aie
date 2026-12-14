//===- AIECoreToStandard.cpp ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIECoreSymbols.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEVec/IR/AIE4StatedModes.h"
#include "aie/Dialect/AIEVec/IR/AIEVecDialect.h"

#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Ptr/IR/PtrOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace xilinx::AIE {
#define GEN_PASS_DEF_AIECORETOSTANDARD
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"
} // namespace xilinx::AIE

using namespace mlir;
using namespace mlir::vector;
using namespace xilinx;
using namespace xilinx::AIE;

static StringRef getArchTargetTriple(AIEArch arch) {
  switch (arch) {
  case AIEArch::AIE1:
    return "aie";
  case AIEArch::AIE2:
    return "aie2";
  case AIEArch::AIE2p:
    return "aie2p";
  case AIEArch::AIE2ps:
    return "aie2ps";
  case AIEArch::AIE4:
    return "aie4";
  }
  llvm::report_fatal_error("unsupported arch");
}

// AIE2PS has no core intrinsic set (see declareAIEIntrinsics).
static bool hasCoreIntrinsics(const AIETargetModel &targetModel) {
  return !isa<AIE2PSTargetModel>(targetModel);
}

// The aie::rounding_mode encoding of an arith::RoundingMode.
static int aieRoundingMode(arith::RoundingMode mode) {
  switch (mode) {
  case arith::RoundingMode::downward:
    return 0; // floor
  case arith::RoundingMode::upward:
    return 1; // ceil
  case arith::RoundingMode::toward_zero:
    return 2; // symmetric_floor
  case arith::RoundingMode::to_nearest_away:
    return 11; // symmetric_inf
  case arith::RoundingMode::to_nearest_even:
    return 12; // conv_even
  }
  llvm_unreachable("unknown arith::RoundingMode");
}

// The prefix of the core intrinsics of `arch`. Only for targets with a core
// intrinsic set: every caller is guarded by checkCoreIntrinsics.
static std::string getIntrinsicPrefix(AIEArch arch) {
  switch (arch) {
  case AIEArch::AIE1:
    return "llvm.aie.";
  case AIEArch::AIE2:
    return "llvm.aie2.";
  case AIEArch::AIE2p:
    return "llvm.aie2p.";
  case AIEArch::AIE4:
    return "llvm.aie4.";
  case AIEArch::AIE2ps:
    break;
  }
  llvm_unreachable("target without core intrinsics");
}

static LogicalResult checkCoreIntrinsics(Operation *op) {
  const auto &targetModel = op->getParentOfType<DeviceOp>().getTargetModel();
  if (hasCoreIntrinsics(targetModel))
    return success();
  return op->emitOpError("has no core lowering for ")
         << stringifyAIEArch(targetModel.getTargetArch());
}

using IntrinsicDecl =
    std::tuple<const char *, std::vector<Type>, std::vector<Type>>;
using IntrinsicDecls = std::vector<IntrinsicDecl>;

static auto getAIE1Intrinsics(OpBuilder &builder) {
  Type int32Type = IntegerType::get(builder.getContext(), 32);
  Type int128Type = IntegerType::get(builder.getContext(), 128);
  Type int384Type = IntegerType::get(builder.getContext(), 384);
  Type floatType = Float32Type::get(builder.getContext());

  // Note that not all of these are valid for a particular design, or needed.
  // For right now, we will just accept the noise.
  IntrinsicDecls functions = {
      {"debug_i32", {int32Type}, {}},
      {"llvm.aie.event0", {}, {}},
      {"llvm.aie.event1", {}, {}},
      {"llvm.aie.put.ms",
       {int32Type, int32Type},
       {}}, //(%channel, %value) -> ()
      {"llvm.aie.put.wms",
       {int32Type, int128Type},
       {}}, //(%channel, %value) -> ()
      {"llvm.aie.put.fms",
       {int32Type, floatType},
       {}},                                          //(%channel, %value) -> ()
      {"llvm.aie.get.ss", {int32Type}, {int32Type}}, //(%channel, %value) -> ()
      {"llvm.aie.get.wss",
       {int32Type},
       {int128Type}},                                 //(%channel, %value) -> ()
      {"llvm.aie.get.fss", {int32Type}, {floatType}}, //(%channel, %value) -> ()
      {"llvm.aie.put.mcd", {int384Type}, {}},
      {"llvm.aie.get.scd", {}, {int384Type}},
      {"llvm.aie.lock.acquire.reg",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie.lock.release.reg",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
  };
  return functions;
}

static auto getAIE2Intrinsics(OpBuilder &builder) {
  Type int32Type = IntegerType::get(builder.getContext(), 32);
  Type accType = VectorType::get({16}, int32Type);
  IntrinsicDecls functions = {
      {"debug_i32", {int32Type}, {}},
      {"llvm.aie2.event", {int32Type}, {}},
      {"llvm.aie2.put.ms", {int32Type, int32Type}, {}}, //(%value, %tlast) -> ()
      {"llvm.aie2.get.ss", {}, {int32Type, int32Type}}, //() -> (%value, %tlast)
      {"llvm.aie2.mcd.write.vec",
       {accType, int32Type},
       {}}, // (%value, %enable) -> ()
      {"llvm.aie2.scd.read.vec",
       {int32Type},
       {accType}}, // (%enable) -> (%value)
      {"llvm.aie2.acquire",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie2.release",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie2.set.ctrl.reg",
       {int32Type, int32Type},
       {}}, //(%reg_id, %value) -> ()
  };
  return functions;
}

static auto getAIE2pIntrinsics(OpBuilder &builder) {
  Type int32Type = IntegerType::get(builder.getContext(), 32);
  Type accType = VectorType::get({16}, int32Type);
  IntrinsicDecls functions = {
      {"debug_i32", {int32Type}, {}},
      {"llvm.aie2p.event", {int32Type}, {}},
      {"llvm.aie2p.put.ms",
       {int32Type, int32Type},
       {}}, //(%value, %tlast) -> ()
      {"llvm.aie2p.get.ss",
       {},
       {int32Type, int32Type}}, //() -> (%value, %tlast)
      {"llvm.aie2p.mcd.write.vec",
       {accType, int32Type},
       {}}, // (%value, %enable) -> ()
      {"llvm.aie2p.scd.read.vec",
       {int32Type},
       {accType}}, // (%enable) -> (%value)
      {"llvm.aie2p.acquire",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie2p.release",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie2p.set.ctrl.reg",
       {int32Type, int32Type},
       {}}, //(%reg_id, %value) -> ()
  };
  return functions;
}

// Names and signatures follow the AIE4 intrinsics of llvm-aie (Peano).
static auto getAIE4Intrinsics(OpBuilder &builder) {
  Type int32Type = IntegerType::get(builder.getContext(), 32);
  // The cascade is 512 bits wide.
  Type accType = VectorType::get({16}, int32Type);
  IntrinsicDecls functions = {
      {"debug_i32", {int32Type}, {}},
      {"llvm.aie4.event", {int32Type}, {}}, //(%event_id) -> ()
      {"llvm.aie4.acquire",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      {"llvm.aie4.release",
       {int32Type, int32Type},
       {}}, //(%lock_id, %lock_val) -> ()
      // The one output stream takes 32, 256 or 512 bits at a time.
      {"llvm.aie4.put.ms", {int32Type, int32Type}, {}}, //(%value, %tlast) -> ()
      {"llvm.aie4.put.ms.v8",
       {VectorType::get({8}, int32Type), int32Type},
       {}}, //(%value, %tlast) -> ()
      {"llvm.aie4.put.ms.v16",
       {VectorType::get({16}, int32Type), int32Type},
       {}}, //(%value, %tlast) -> ()
      // The operand selects input stream 0 or 1, read 1024 or 512 bits at a
      // time.
      {"llvm.aie4.get.ss",
       {int32Type},
       {VectorType::get({32}, int32Type)}}, //(%stream) -> (%value)
      {"llvm.aie4.getl.wss",
       {int32Type},
       {VectorType::get({16}, int32Type)}}, //(%stream) -> (%value)
      {"llvm.aie4.mcd.write.vec",
       {accType, int32Type},
       {}}, // (%value, %enable) -> ()
      {"llvm.aie4.scd.read.vec",
       {int32Type},
       {accType}}, // (%enable) -> (%value)
      {"llvm.aie4.set.ctrl.reg",
       {int32Type, int32Type},
       {}}, // (%register, %value) -> ()
  };
  return functions;
}

// On AIE4, a declaration the module already holds with the same type is
// reused.
static void declareAIEIntrinsics(AIEArch arch, OpBuilder &builder) {
  auto registerIntrinsics = [&builder, arch](const IntrinsicDecls &functions) {
    Operation *module = builder.getInsertionBlock()->getParentOp();
    for (auto &i : functions) {
      auto [name, argTypes, retTypes] = i;
      auto type = FunctionType::get(builder.getContext(), argTypes, retTypes);
      if (arch == AIEArch::AIE4)
        if (auto existing = dyn_cast_or_null<func::FuncOp>(
                SymbolTable::lookupSymbolIn(module, name)))
          if (existing.getFunctionType() == type)
            continue;
      func::FuncOp::create(builder, builder.getUnknownLoc(), name, type)
          .setPrivate();
    }
  };
  switch (arch) {
  case AIEArch::AIE1:
    registerIntrinsics(getAIE1Intrinsics(builder));
    return;
  case AIEArch::AIE2:
    registerIntrinsics(getAIE2Intrinsics(builder));
    return;
  case AIEArch::AIE2p:
    registerIntrinsics(getAIE2pIntrinsics(builder));
    return;
  case AIEArch::AIE4:
    registerIntrinsics(getAIE4Intrinsics(builder));
    return;
  case AIEArch::AIE2ps:
    // No intrinsic set: checkCoreIntrinsics rejects ops that need one.
    return;
  }
  llvm::report_fatal_error("unsupported arch");
}

// Move all the ops with OpTy inside device, to just before the device.
template <typename OpTy>
static void outlineOps(DeviceOp device) {
  SmallVector<OpTy, 16> ops;
  for (const auto &op : device.getOps<OpTy>())
    ops.push_back(op);

  for (const auto &op : ops)
    op->moveBefore(device);
}

// Move all the func.func ops inside device to just before the device. With
// `mergeDecls` (AIE4, whose cores call llvm.aie4.set.ctrl.reg), a plain
// declaration the module already holds with the same type, such as an
// intrinsic this pass declares, is dropped rather than duplicated: calls refer
// to it by name. A declaration with attributes is kept and still collides.
static void outlineFuncs(DeviceOp device, ModuleOp module, bool mergeDecls) {
  SmallVector<func::FuncOp, 16> funcs;
  for (func::FuncOp f : device.getOps<func::FuncOp>())
    funcs.push_back(f);

  for (func::FuncOp f : funcs) {
    auto existing = module.lookupSymbol<func::FuncOp>(f.getSymNameAttr());
    if (mergeDecls && existing && existing.isExternal() && f.isExternal() &&
        existing.getFunctionType() == f.getFunctionType() &&
        f->getDiscardableAttrDictionary().empty() && !f.getArgAttrs() &&
        !f.getResAttrs())
      f.erase();
    else
      f->moveBefore(device);
  }
}

// Keep LLVM helpers and their declarations alongside the outlined callers.
// As with func.func, other helpers can still reference them after core
// filtering.
static LogicalResult outlineLLVMFuncs(DeviceOp device, ModuleOp module) {
  for (auto f : llvm::make_early_inc_range(device.getOps<LLVM::LLVMFuncOp>())) {
    if (Operation *existing = module.lookupSymbol(f.getSymNameAttr())) {
      auto decl = dyn_cast<LLVM::LLVMFuncOp>(existing);
      if (decl && decl.isExternal() && f.isExternal() &&
          decl->getAttrDictionary() == f->getAttrDictionary()) {
        f.erase();
        continue;
      }
      return f.emitOpError("cannot outline LLVM function: module already "
                           "contains symbol @")
             << f.getSymName();
    }
    f->moveBefore(device);
  }
  return success();
}

// The outlined core function must not use values of the device, which is
// erased. Give the core its own copy of each outside constant it uses and
// diagnose any other outside value.
static LogicalResult sinkOutsideValuesIntoCore(CoreOp core) {
  Region &body = core.getBody();
  OpBuilder builder = OpBuilder::atBlockBegin(&body.front());
  DenseMap<Value, Value> copies;
  WalkResult result = body.walk([&](Operation *op) {
    for (OpOperand &operand : op->getOpOperands()) {
      Value value = operand.get();
      if (body.isAncestor(value.getParentRegion()))
        continue;
      Operation *def = value.getDefiningOp();
      if (!def || !def->hasTrait<OpTrait::ConstantLike>()) {
        InFlightDiagnostic diag =
            op->emitOpError("uses a value defined outside its aie.core, "
                            "which cannot be outlined");
        diag.attachNote(value.getLoc()) << "value defined here";
        return WalkResult::interrupt();
      }
      Value &copy = copies[value];
      if (!copy) {
        Operation *clone = builder.clone(*def);
        builder.setInsertionPointAfter(clone);
        copy = clone->getResult(cast<OpResult>(value).getResultNumber());
      }
      operand.set(copy);
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

namespace {
template <typename MyAIEOp>
struct AIEOpRemoval : OpConversionPattern<MyAIEOp> {
  using OpConversionPattern<MyAIEOp>::OpConversionPattern;
  using OpAdaptor = typename MyAIEOp::Adaptor;
  ModuleOp &module;

  AIEOpRemoval(MLIRContext *context, ModuleOp &m, PatternBenefit benefit = 1)
      : OpConversionPattern<MyAIEOp>(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(MyAIEOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIEDebugOpToStdLowering : OpConversionPattern<DebugOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEDebugOpToStdLowering(MLIRContext *context, ModuleOp &m,
                          PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(DebugOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(checkCoreIntrinsics(op)))
      return failure();
    std::string funcName = "debug_i32";
    auto func = module.lookupSymbol<func::FuncOp>(funcName);
    if (!func)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    SmallVector<Value, 1> args;
    args.push_back(op.getArg());
    func::CallOp::create(rewriter, op.getLoc(), func, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIEPutStreamToStdLowering : OpConversionPattern<PutStreamOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEPutStreamToStdLowering(MLIRContext *context, ModuleOp &m,
                            PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(PutStreamOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(checkCoreIntrinsics(op)))
      return failure();
    auto device = op->getParentOfType<DeviceOp>();
    const auto &targetModel = device.getTargetModel();
    std::string funcName =
        getIntrinsicPrefix(targetModel.getTargetArch()) + "put.";

    // Only AIE4 writes vectors (see PutStreamOp::verify).
    if (auto vectorType = dyn_cast<VectorType>(op.getStreamValue().getType()))
      funcName += vectorType.getNumElements() == 8 ? "ms.v8" : "ms.v16";
    else if (op.isWideStream())
      funcName += "wms";
    else if (op.isFloatStream())
      funcName += "fms";
    else
      funcName += "ms";

    auto putMSFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!putMSFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    SmallVector<Value, 2> args;
    if (targetModel.getTargetArch() == AIEArch::AIE1) {
      args.push_back(op.getChannel());
      args.push_back(op.getStreamValue());
    } else {
      args.push_back(op.getStreamValue());
      args.push_back(arith::ConstantOp::create(
          rewriter, op.getLoc(), IntegerType::get(rewriter.getContext(), 32),
          rewriter.getI32IntegerAttr(0))); // tlast
    }
    func::CallOp::create(rewriter, op.getLoc(), putMSFunc, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIEGetStreamToStdLowering : OpConversionPattern<GetStreamOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEGetStreamToStdLowering(MLIRContext *context, ModuleOp &m,
                            PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(GetStreamOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(checkCoreIntrinsics(op)))
      return failure();
    auto device = op->getParentOfType<DeviceOp>();
    const auto &targetModel = device.getTargetModel();
    if (isa<AIE4TargetModel>(targetModel))
      return lowerAIE4(op, rewriter);
    std::string funcName =
        getIntrinsicPrefix(targetModel.getTargetArch()) + "get.";

    if (op.isWideStream())
      funcName += "wss";
    else if (op.isFloatStream())
      funcName += "fss";
    else
      funcName += "ss";

    auto getSSFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!getSSFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    SmallVector<Value, 2> args;
    if (targetModel.getTargetArch() == AIEArch::AIE1)
      args.push_back(op.getChannel());
    auto getSSCall =
        func::CallOp::create(rewriter, op.getLoc(), getSSFunc, args);
    rewriter.replaceOp(op, getSSCall.getResult(0));
    // Capture TLAST in AIEv2?
    return success();
  }

  // The verifier guarantees a fixed rank-1 vector of 16 or 32 i32 elements and
  // rejects constant stream indices other than 0 and 1.
  LogicalResult lowerAIE4(GetStreamOp op,
                          ConversionPatternRewriter &rewriter) const {
    auto vectorType = cast<VectorType>(op.getStreamValue().getType());
    StringRef funcName = vectorType.getNumElements() == 32
                             ? "llvm.aie4.get.ss"
                             : "llvm.aie4.getl.wss";
    auto getSSFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!getSSFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;

    Location loc = op.getLoc();
    Value stream = op.getChannel();
    if (!stream.getType().isSignlessInteger())
      return op.emitOpError("AIE4 stream index must be a signless integer");
    Type i32Type = rewriter.getI32Type();
    unsigned width = stream.getType().getIntOrFloatBitWidth();
    if (width < 32)
      stream = arith::ExtUIOp::create(rewriter, loc, i32Type, stream);
    else if (width > 32)
      stream = arith::TruncIOp::create(rewriter, loc, i32Type, stream);

    auto call =
        func::CallOp::create(rewriter, loc, getSSFunc, ValueRange{stream});
    rewriter.replaceOp(op, call.getResult(0));
    return success();
  }
};

struct AIEPutCascadeToStdLowering : OpConversionPattern<PutCascadeOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEPutCascadeToStdLowering(MLIRContext *context, ModuleOp &m,
                             PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(PutCascadeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(checkCoreIntrinsics(op)))
      return failure();
    auto device = op->getParentOfType<DeviceOp>();
    const auto &targetModel = device.getTargetModel();
    AIEArch arch = targetModel.getTargetArch();
    std::string funcName = arch == AIEArch::AIE1
                               ? "llvm.aie.put.mcd"
                               : getIntrinsicPrefix(arch) + "mcd.write.vec";
    auto putMCDFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!putMCDFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    SmallVector<Value, 2> args;
    Value cascadeValue = op.getCascadeValue();

    // Check if we need a bitcast for the input value
    Type expectedInputType = putMCDFunc.getFunctionType().getInput(0);
    Type actualInputType = cascadeValue.getType();

    if (expectedInputType != actualInputType) {
      // Create a bitcast operation to convert from actual input type to
      // expected type
      cascadeValue = vector::BitCastOp::create(rewriter, op.getLoc(),
                                               expectedInputType, cascadeValue);
    }

    args.push_back(cascadeValue);
    // Every architecture after AIE1 takes an enable operand.
    if (arch != AIEArch::AIE1)
      args.push_back(arith::ConstantOp::create(
          rewriter, op.getLoc(), IntegerType::get(rewriter.getContext(), 32),
          rewriter.getI32IntegerAttr(1))); // enable

    func::CallOp::create(rewriter, op.getLoc(), putMCDFunc, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIEGetCascadeToStdLowering : OpConversionPattern<GetCascadeOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEGetCascadeToStdLowering(MLIRContext *context, ModuleOp &m,
                             PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(GetCascadeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(checkCoreIntrinsics(op)))
      return failure();
    auto device = op->getParentOfType<DeviceOp>();
    const auto &targetModel = device.getTargetModel();
    AIEArch arch = targetModel.getTargetArch();
    std::string funcName = arch == AIEArch::AIE1
                               ? "llvm.aie.get.scd"
                               : getIntrinsicPrefix(arch) + "scd.read.vec";
    auto getSCDFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!getSCDFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    SmallVector<Value, 2> args;
    if (arch != AIEArch::AIE1)
      args.push_back(arith::ConstantOp::create(
          rewriter, op.getLoc(), IntegerType::get(rewriter.getContext(), 32),
          rewriter.getI32IntegerAttr(1))); // enable

    auto getSCDCall =
        func::CallOp::create(rewriter, op.getLoc(), getSCDFunc, args);
    Value result = getSCDCall.getResult(0);

    // Check if we need a bitcast
    Type expectedType = op.getResult().getType();
    Type intrinsicReturnType = result.getType();

    if (expectedType != intrinsicReturnType) {
      // Create a bitcast operation to convert from intrinsic return type to
      // expected type
      result = vector::BitCastOp::create(rewriter, op.getLoc(), expectedType,
                                         result);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct AIEUseLockToStdLowering : OpConversionPattern<UseLockOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEUseLockToStdLowering(MLIRContext *context, ModuleOp &m,
                          PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}
  LogicalResult
  matchAndRewrite(UseLockOp useLock, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<DeviceOp>(useLock->getParentOp())) {
      auto device = useLock->getParentOfType<DeviceOp>();
      if (!device) {
        return module.emitOpError("Device Not found!");
      }
      const auto &targetModel = device.getTargetModel();
      // A lock in a core or in any function needs an intrinsic, whether or
      // not an exported core calls the function. Any other lock (DMA
      // regions, runtime sequences) is erased with its parent.
      if (!hasCoreIntrinsics(targetModel)) {
        if (useLock->getParentOfType<CoreOp>() ||
            useLock->getParentOfType<func::FuncOp>())
          return checkCoreIntrinsics(useLock);
        rewriter.eraseOp(useLock);
        return success();
      }

      // Generate the intrinsic name
      std::string funcName = getIntrinsicPrefix(targetModel.getTargetArch());
      if (targetModel.getTargetArch() == AIEArch::AIE1)
        funcName += "lock.";
      if (useLock.acquire() || useLock.acquireGE())
        funcName += "acquire";
      else if (useLock.release())
        funcName += "release";
      if (targetModel.getTargetArch() == AIEArch::AIE1)
        funcName += ".reg";

      auto useLockFunc = module.lookupSymbol<func::FuncOp>(funcName);
      if (!useLockFunc)
        return useLock.emitOpError("Could not find the intrinsic function!");

      SmallVector<Value, 2> args;
      auto i32Ty = IntegerType::get(rewriter.getContext(), 32);
      args.push_back(arith::IndexCastOp::create(rewriter, useLock.getLoc(),
                                                i32Ty, useLock.getLock()));

      Value value = adaptor.getValue();
      // AIE2 and AIE4 acquire-greater-equal is encoded as a negative value, so
      // negate it at runtime.
      if (useLock.acquireGE()) {
        Value zero = arith::ConstantOp::create(
            rewriter, useLock.getLoc(), i32Ty, rewriter.getI32IntegerAttr(0));
        value = arith::SubIOp::create(rewriter, useLock.getLoc(), zero, value);
      }
      args.push_back(value);

      func::CallOp::create(rewriter, useLock.getLoc(), useLockFunc, args);
    }
    rewriter.eraseOp(useLock);
    return success();
  }
};

struct AIEBufferToStandard : OpConversionPattern<BufferOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;
  AIEBufferToStandard(MLIRContext *context, ModuleOp &m,
                      PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}
  LogicalResult
  matchAndRewrite(BufferOp buffer, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The core's own sections fill this extent; nothing refers to it by name.
    if (buffer.getCoreData()) {
      rewriter.eraseOp(buffer);
      return success();
    }
    rewriter.setInsertionPointToStart(module.getBody());
    auto t = buffer.getType();
    auto symName = buffer.name().getValue();
    // A declaration, never a definition: a buffer lives at the address the
    // allocator chose, and the linker supplies that address from the generated
    // script or BCF. `initial_value` is device state, written by whoever
    // configures the device -- the CDO writer, or mlir_aie_initialize_buffers
    // on the simulator path. A definition here would place the bytes wherever
    // `*(.data*)` lands, which costs the core's data region a copy it never
    // reads.
    memref::GlobalOp::create(rewriter, buffer.getLoc(), symName,
                             rewriter.getStringAttr("public"), buffer.getType(),
                             /*initial_value=*/nullptr, /*constant*/ false,
                             /*alignment*/ nullptr);

    for (auto &use : make_early_inc_range(buffer.getResult().getUses())) {
      Operation *user = use.getOwner();
      rewriter.setInsertionPoint(user);
      auto allocated =
          memref::GetGlobalOp::create(rewriter, buffer.getLoc(), t, symName);
      // Assume that buffers are aligned so they can be vectorized.
      memref::AssumeAlignmentOp::create(rewriter, buffer.getLoc(), allocated,
                                        32);

      use.set(allocated.getResult());
    }

    rewriter.eraseOp(buffer);
    return success();
  }
};

// AIE4 mode registers; the rules are in the aie-standard-lowering pass
// description. They are written once per core rather than around each op
// because Peano can fold a conversion into its store past a later
// control-register write. Sign registers, and those Peano sets before each
// use, are left alone.

// Control-register ids taken by llvm.aie4.set.ctrl.reg.
static constexpr int32_t kAIE4CrVecSat = 23;
static constexpr int32_t kAIE4CrVecRnd = 24;
static constexpr int32_t kAIE4CrFPConvSat = 44;
static constexpr int32_t kAIE4CrSat = 45;
static constexpr int32_t kAIE4CrRnd = 46;
static constexpr int32_t kAIE4CrFPOrder = 47;

// The core-entry mode values.
static constexpr int32_t kAIE4DefaultVecRnd =
    static_cast<int32_t>(aievec::AIE4RoundingMode::ConvEven);
static constexpr int32_t kAIE4DefaultRnd =
    static_cast<int32_t>(aievec::AIE4RoundingMode::ConvEven);
static constexpr int32_t kAIE4DefaultSat =
    static_cast<int32_t>(aievec::AIE4SaturationMode::Truncate);
static constexpr int32_t kAIE4DefaultVecSat = 0;
static constexpr int32_t kAIE4DefaultFPOrder = 0;
static constexpr int32_t kAIE4DefaultFPConvSat = 0;

namespace {
struct AIE4CoreEntryModes {
  int32_t rnd = kAIE4DefaultRnd;
  int32_t sat = kAIE4DefaultSat;
};
} // namespace

// Whether `op` needs crRnd = 12 (round to nearest even): Peano computes its
// bf16/f16 result in f32 or integers and narrows with a crRnd-reading VCONV.
static bool isGenericAIE4RndReader(Operation *op) {
  if (op->getNumResults() == 0)
    return false;
  Type elemTy = getElementTypeOrSelf(op->getResult(0).getType());
  if (!elemTy.isBF16() && !elemTy.isF16())
    return false;
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
          arith::RemFOp, arith::SIToFPOp, arith::UIToFPOp, arith::TruncFOp,
          vector::FMAOp, vector::ReductionOp, vector::MultiDimReductionOp,
          vector::ContractionOp, vector::OuterProductOp, vector::ScanOp>(op))
    return true;
  // Mixed-dialect cores can already contain LLVM arithmetic. Match the
  // operations that can round, excluding exact sign changes and min/max.
  if (isa<LLVM::FAddOp, LLVM::FSubOp, LLVM::FMulOp, LLVM::FDivOp, LLVM::FRemOp,
          LLVM::SIToFPOp, LLVM::UIToFPOp, LLVM::FPTruncOp, LLVM::FMAOp,
          LLVM::FMulAddOp, LLVM::vector_reduce_fadd, LLVM::vector_reduce_fmul,
          LLVM::VPReduceFAddOp, LLVM::VPReduceFMulOp, LLVM::MatrixMultiplyOp>(
          op))
    return true;
  if (isa<LLVM::ACosOp, LLVM::ASinOp, LLVM::ATanOp, LLVM::ATan2Op, LLVM::CosOp,
          LLVM::CoshOp, LLVM::ExpOp, LLVM::Exp2Op, LLVM::Exp10Op,
          LLVM::LoadExpOp, LLVM::LogOp, LLVM::Log2Op, LLVM::Log10Op,
          LLVM::PowOp, LLVM::PowIOp, LLVM::SinOp, LLVM::SinhOp, LLVM::SqrtOp,
          LLVM::TanOp, LLVM::TanhOp>(op))
    return true;
  return isa<math::MathDialect>(op->getDialect()) &&
         !isa<math::AbsFOp, math::CopySignOp>(op);
}

// Whether `op` converts float to signed int. The conversion saturates to the
// symmetric bound when crSat bit 1 is set, clipping the in-range -2^31.
static bool isSignedAIE4FloatToInt(Operation *op) {
  auto conv = dyn_cast<aievec::AIE4ConvF32I32Op>(op);
  return conv && conv.getIsSigned();
}

// The (register, value) operands of `op` if it calls llvm.aie4.set.ctrl.reg,
// through func.call, llvm.call or llvm.call_intrinsic.
static std::optional<std::pair<Value, Value>>
getAIE4SetCtrlRegOperands(Operation *op) {
  std::optional<StringRef> callee;
  if (auto call = dyn_cast<func::CallOp>(op))
    callee = call.getCallee();
  else if (auto call = dyn_cast<LLVM::CallOp>(op))
    callee = call.getCallee();
  else if (auto call = dyn_cast<LLVM::CallIntrinsicOp>(op))
    callee = call.getIntrin();
  if (callee != "llvm.aie4.set.ctrl.reg" || op->getNumOperands() != 2)
    return std::nullopt;
  return std::make_pair(op->getOperand(0), op->getOperand(1));
}

// Whether `op` may write crRnd or crSat: inline asm, or set.ctrl.reg of those
// or an unknown register. Calls are not mode writes.
static bool mayWriteAIE4Modes(Operation *op) {
  if (isa<LLVM::InlineAsmOp>(op))
    return true;
  std::optional<std::pair<Value, Value>> operands =
      getAIE4SetCtrlRegOperands(op);
  if (!operands)
    return false;
  APInt id;
  if (!matchPattern(operands->first, m_ConstantInt(&id)))
    return true;
  return id == kAIE4CrRnd || id == kAIE4CrSat;
}

// Whether `op` may set crSat bit 1 (symmetric saturation): inline asm, or
// set.ctrl.reg of crSat or an unknown register, with a value not known to
// have bit 1 clear.
static bool maySetAIE4SymmetricSat(Operation *op) {
  if (isa<LLVM::InlineAsmOp>(op))
    return true;
  std::optional<std::pair<Value, Value>> operands =
      getAIE4SetCtrlRegOperands(op);
  if (!operands)
    return false;
  APInt id;
  if (matchPattern(operands->first, m_ConstantInt(&id)) && id != kAIE4CrSat)
    return false;
  APInt value;
  if (!matchPattern(operands->second, m_ConstantInt(&value)))
    return true;
  return value.getBitWidth() > 1 && value[1];
}

// Visit `root` and, once each, every func.func or llvm.func body it calls or
// takes the address of, so that an indirect call counts as a call.
static void walkAIE4ModesAndCallees(Operation *root,
                                    function_ref<WalkResult(Operation *)> fn) {
  SmallVector<Operation *> worklist{root};
  SmallPtrSet<Operation *, 8> visited{root};
  auto visit = [&](Operation *callee) {
    if (callee && visited.insert(callee).second)
      worklist.push_back(callee);
  };
  auto visitFunc = [&](Operation *from, FlatSymbolRefAttr symbol) {
    auto callee =
        SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(from, symbol);
    if (callee && !callee.isExternal())
      visit(callee);
  };
  auto visitLLVMFunc = [&](Operation *from, FlatSymbolRefAttr symbol) {
    auto callee =
        SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(from, symbol);
    if (callee && !callee.isExternal())
      visit(callee);
  };
  while (!worklist.empty()) {
    Operation *body = worklist.pop_back_val();
    WalkResult r = body->walk([&](Operation *op) -> WalkResult {
      if (auto call = dyn_cast<func::CallOp>(op)) {
        visitFunc(call, call.getCalleeAttr());
      } else if (auto ref = dyn_cast<func::ConstantOp>(op)) {
        visitFunc(ref, ref.getValueAttr());
      } else if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        if (FlatSymbolRefAttr symbol = call.getCalleeAttr())
          visitLLVMFunc(call, symbol);
      } else if (auto ref = dyn_cast<LLVM::AddressOfOp>(op)) {
        visitLLVMFunc(ref, ref.getGlobalNameAttr());
      }
      return fn(op);
    });
    if (r.wasInterrupted())
      return;
  }
}

// Collect what the core and its callees need of crRnd and crSat, and reject
// conflicting needs.
static FailureOr<AIE4CoreEntryModes> scanAIE4CoreEntryModes(CoreOp core) {
  Operation *rneReader = nullptr;
  // The first op stating each register, and the first one stating another
  // value.
  Operation *rndOp[2] = {nullptr, nullptr};
  Operation *satOp[2] = {nullptr, nullptr};
  int32_t rndVal[2] = {0, 0};
  int32_t satVal[2] = {0, 0};
  Operation *floatToInt = nullptr;
  Operation *clobber = nullptr;
  Operation *symmetricSatWriter = nullptr;
  bool failedScan = false;
  walkAIE4ModesAndCallees(core, [&](Operation *op) -> WalkResult {
    if (auto truncOp = dyn_cast<arith::TruncFOp>(op)) {
      std::optional<arith::RoundingMode> mode = truncOp.getRoundingmode();
      if (mode && *mode != arith::RoundingMode::to_nearest_even &&
          isGenericAIE4RndReader(op)) {
        truncOp.emitOpError("rounds ")
            << arith::stringifyRoundingMode(*mode)
            << ", but AIE4 cores round float narrowing to nearest even "
               "(crRnd = 12)";
        failedScan = true;
        return WalkResult::interrupt();
      }
    }
    if (!rneReader && isGenericAIE4RndReader(op))
      rneReader = op;
    if (std::optional<int32_t> rnd = aievec::getAIE4StatedRnd(op)) {
      if (!rndOp[0]) {
        rndOp[0] = op;
        rndVal[0] = *rnd;
      } else if (!rndOp[1] && rndVal[0] != *rnd) {
        rndOp[1] = op;
        rndVal[1] = *rnd;
      }
    }
    if (std::optional<int32_t> sat = aievec::getAIE4StatedSat(op)) {
      if (!satOp[0]) {
        satOp[0] = op;
        satVal[0] = *sat;
      } else if (!satOp[1] && satVal[0] != *sat) {
        satOp[1] = op;
        satVal[1] = *sat;
      }
    }
    if (!floatToInt && isSignedAIE4FloatToInt(op))
      floatToInt = op;
    if (!clobber && mayWriteAIE4Modes(op))
      clobber = op;
    if (!symmetricSatWriter && maySetAIE4SymmetricSat(op))
      symmetricSatWriter = op;
    return WalkResult::advance();
  });
  if (failedScan)
    return failure();

  AIE4CoreEntryModes modes;
  if (rndOp[1]) {
    int32_t a = rndVal[0];
    int32_t b = rndVal[1];
    auto diag = core.emitOpError("holds ops that need different rounding "
                                 "modes (crRnd = ")
                << a << " and crRnd = " << b << "); a core has one crRnd";
    diag.attachNote(rndOp[0]->getLoc())
        << "needs " << aievec::describeAIE4Rnd(a);
    diag.attachNote(rndOp[1]->getLoc())
        << "needs " << aievec::describeAIE4Rnd(b);
    return failure();
  }
  if (rndOp[0]) {
    modes.rnd = rndVal[0];
    if (modes.rnd != kAIE4DefaultRnd && rneReader) {
      auto diag = core.emitOpError("holds an op that needs ")
                  << aievec::describeAIE4Rnd(modes.rnd)
                  << " and one that rounds to nearest even (crRnd = 12); a "
                     "core has one crRnd";
      diag.attachNote(rndOp[0]->getLoc())
          << "needs " << aievec::describeAIE4Rnd(modes.rnd);
      diag.attachNote(rneReader->getLoc()) << "needs crRnd = 12";
      return failure();
    }
  }
  if (satOp[1]) {
    int32_t a = satVal[0];
    int32_t b = satVal[1];
    auto diag = core.emitOpError("holds ops that need different saturation "
                                 "modes (crSat = ")
                << a << " and crSat = " << b << "); a core has one crSat";
    diag.attachNote(satOp[0]->getLoc())
        << "needs " << aievec::describeAIE4Sat(a);
    diag.attachNote(satOp[1]->getLoc())
        << "needs " << aievec::describeAIE4Sat(b);
    return failure();
  }
  if (satOp[0]) {
    modes.sat = satVal[0];
    if (modes.sat ==
            static_cast<int32_t>(aievec::AIE4SaturationMode::Symmetric) &&
        floatToInt) {
      auto diag = core.emitOpError("holds an op that needs ")
                  << aievec::describeAIE4Sat(modes.sat)
                  << " and a signed float -> int conversion, which would "
                     "then clip -2^31";
      diag.attachNote(satOp[0]->getLoc())
          << "needs " << aievec::describeAIE4Sat(modes.sat);
      diag.attachNote(floatToInt->getLoc()) << "needs crSat bit 1 clear";
      return failure();
    }
  }
  if ((rndOp[0] || satOp[0]) && clobber) {
    Operation *stated = rndOp[0] ? rndOp[0] : satOp[0];
    auto diag = core.emitOpError(
        "holds an op that states a mode, which core entry establishes, and "
        "an op that may write the mode registers");
    diag.attachNote(stated->getLoc()) << "states a mode";
    diag.attachNote(clobber->getLoc()) << "may write crRnd or crSat";
    return failure();
  }
  if (floatToInt && symmetricSatWriter) {
    auto diag = core.emitOpError(
        "holds a signed float -> int conversion, which needs crSat bit 1 "
        "clear, and an op that may set it");
    diag.attachNote(floatToInt->getLoc()) << "needs crSat bit 1 clear";
    diag.attachNote(symmetricSatWriter->getLoc()) << "may set crSat bit 1";
    return failure();
  }
  return modes;
}

static void emitAIE4CoreEntryModes(func::FuncOp coreFunc,
                                   const AIE4CoreEntryModes &modes,
                                   ModuleOp module,
                                   ConversionPatternRewriter &rewriter) {
  auto setCtrlReg = module.lookupSymbol<func::FuncOp>("llvm.aie4.set.ctrl.reg");
  assert(setCtrlReg && "AIE4 intrinsics are declared before outlining");
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&coreFunc.getBody().front());
  Location loc = coreFunc.getLoc();
  auto write = [&](int32_t reg, int32_t value) {
    Value r = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getI32IntegerAttr(reg));
    Value v = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getI32IntegerAttr(value));
    func::CallOp::create(rewriter, loc, setCtrlReg, ValueRange{r, v});
  };
  write(kAIE4CrVecSat, kAIE4DefaultVecSat);
  write(kAIE4CrVecRnd, kAIE4DefaultVecRnd);
  write(kAIE4CrFPConvSat, kAIE4DefaultFPConvSat);
  write(kAIE4CrSat, modes.sat);
  write(kAIE4CrRnd, modes.rnd);
  write(kAIE4CrFPOrder, kAIE4DefaultFPOrder);
}

// Whether `core` is exported: tilecol and tilerow, where not -1, select it.
static bool isExportedCore(CoreOp core, int tileCol, int tileRow) {
  return (tileRow == -1 || tileRow == core.rowIndex()) &&
         (tileCol == -1 || tileCol == core.colIndex());
}

struct AIECoreToStandardFunc : OpConversionPattern<CoreOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;
  IRMapping &mapper;
  DenseMap<Operation *, SmallVector<BufferOp, 4>> &tileToBuffers;
  // The checked entry modes of each exported AIE4 core.
  const DenseMap<Operation *, AIE4CoreEntryModes> &aie4EntryModes;
  int tileCol = 0;
  int tileRow = 0;

  AIECoreToStandardFunc(
      MLIRContext *context, ModuleOp &m, IRMapping &mapper,
      DenseMap<Operation *, SmallVector<BufferOp, 4>> &tileToBuffers,
      const DenseMap<Operation *, AIE4CoreEntryModes> &aie4EntryModes,
      PatternBenefit benefit = 1, int tileCol = 1, int tileRow = 1)
      : OpConversionPattern(context, benefit), module(m), mapper(mapper),
        tileToBuffers(tileToBuffers), aie4EntryModes(aie4EntryModes),
        tileCol(tileCol), tileRow(tileRow) {}

  LogicalResult
  matchAndRewrite(CoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    int col = op.colIndex();
    int row = op.rowIndex();

    // Only pull code for the indicated function
    if (!isExportedCore(op, tileCol, tileRow)) {
      rewriter.eraseOp(op);
      return success();
    }

    // The parent should be an AIE.device op.
    rewriter.setInsertionPointAfter(op->getParentOp());

    std::string coreName = coreFrameSymbolName(col, row);
    auto coreFunc =
        func::FuncOp::create(rewriter, op.getLoc(), coreName,
                             FunctionType::get(rewriter.getContext(), {}, {}));

    rewriter.cloneRegionBefore(op.getBody(), coreFunc.getBody(),
                               coreFunc.getBody().begin(), mapper);

    // Set saturation and rounding modes at core entry for AIE2/AIE2p, but
    // only if the core body contains aievec.srs or bf16 aievec.matmul ops.
    // Skip for cores with only lock/stream ops to avoid breaking existing
    // test SSA naming.
    bool hasSRS = false;
    bool hasIntegerSRS = false;
    // Whether an SRS is only correct with saturation on (its `saturate`).
    bool needsSaturation = false;
    bool hasBF16Matmul = false;
    // The rounding an SRS asks for (its roundingmode, as arith encodes it),
    // and whether two of them disagree.
    std::optional<arith::RoundingMode> askedRounding;
    bool roundingConflict = false;
    auto scan = [&](Operation *childOp) {
      StringRef opName = childOp->getName().getStringRef();
      if (opName == "aievec.srs") {
        hasSRS = true;
        if (childOp->hasAttr("saturate"))
          needsSaturation = true;
        if (auto mode = childOp->getAttrOfType<arith::RoundingModeAttr>(
                "roundingmode")) {
          if (askedRounding && *askedRounding != mode.getValue())
            roundingConflict = true;
          askedRounding = mode.getValue();
        }
        // Check if this is an integer SRS (e.g., i32→i8) vs float SRS
        // (e.g., f32→bf16). Integer SRS needs positive_inf rounding to
        // match C++ kernel behavior; float SRS works better with floor.
        if (childOp->getNumResults() > 0) {
          auto resultType = childOp->getResult(0).getType();
          if (auto vecType = dyn_cast<VectorType>(resultType)) {
            if (vecType.getElementType().isInteger())
              hasIntegerSRS = true;
          }
        }
      }
      // Detect bf16 matmul ops — these need conv_even rounding to avoid
      // systematic negative bias from floor rounding in BFP16 arithmetic.
      // On AIE2P a bf16 matmul is a bfp16 one: aievec.to_bfp16 converts its
      // bf16 operands, and aievec.matmul_aie2p_bfp16 may take them loaded.
      if (opName == "aievec.to_bfp16" || opName == "aievec.matmul_aie2p_bfp16")
        hasBF16Matmul = true;
      if (opName == "aievec.matmul" || opName == "aievec.matmul_aie2p") {
        if (childOp->getNumOperands() > 0) {
          auto lhsType = childOp->getOperand(0).getType();
          if (auto vecType = dyn_cast<VectorType>(lhsType))
            if (vecType.getElementType().isBF16())
              hasBF16Matmul = true;
        }
      }
    };
    coreFunc.walk(scan);
    auto device = op->getParentOfType<DeviceOp>();
    // The ops may sit in a func the core calls. AIE4 sets its own modes
    // below; the names scanned for are not AIE4 ops.
    if (device) {
      SmallVector<func::FuncOp> worklist;
      DenseSet<Operation *> visited;
      auto addCallees = [&](Operation *root) {
        root->walk([&](func::CallOp call) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              device, call.getCalleeAttr());
          if (callee && visited.insert(callee).second)
            worklist.push_back(callee);
        });
      };
      addCallees(coreFunc);
      while (!worklist.empty()) {
        func::FuncOp callee = worklist.pop_back_val();
        callee.walk(scan);
        addCallees(callee);
      }
    }
    if (roundingConflict)
      return op.emitOpError("rounds with more than one rounding mode, but a "
                            "core has one");
    if (hasSRS || hasBF16Matmul) {
      if (device) {
        AIEArch arch = device.getTargetModel().getTargetArch();
        if (!hasCoreIntrinsics(device.getTargetModel()))
          return op.emitOpError("needs the rounding and saturation modes set "
                                "for aievec.srs or bf16 matmul, which has no "
                                "lowering for ")
                 << stringifyAIEArch(arch);
        if (arch == AIEArch::AIE2 || arch == AIEArch::AIE2p) {
          std::string ctrlRegFuncName = (arch == AIEArch::AIE2p)
                                            ? "llvm.aie2p.set.ctrl.reg"
                                            : "llvm.aie2.set.ctrl.reg";
          auto ctrlRegFunc = module.lookupSymbol<func::FuncOp>(ctrlRegFuncName);
          if (ctrlRegFunc) {
            Block &entryBlock = coreFunc.getBody().front();
            rewriter.setInsertionPointToStart(&entryBlock);
            Location loc = op.getLoc();
            // Register indices differ between AIE2 and AIE2P:
            //   AIE2:  crSat=9, crRnd=6
            //   AIE2P: crSat=0, crRnd=1
            // On AIE2P, saturation is turned on only for a core with an SRS
            // that needs it. Other cores keep the AIE2 index (9), which on
            // AIE2P is crPackSize, so their SRS ops wrap around as before.
            int satRegIdx = (arch == AIEArch::AIE2p && needsSaturation) ? 0 : 9;
            int rndRegIdx = (arch == AIEArch::AIE2p) ? 1 : 6;
            // saturation_mode::saturate = 1
            auto cSatIdx = arith::ConstantOp::create(
                rewriter, loc, rewriter.getI32IntegerAttr(satRegIdx));
            auto c1 = arith::ConstantOp::create(rewriter, loc,
                                                rewriter.getI32IntegerAttr(1));
            func::CallOp::create(rewriter, loc, ctrlRegFunc,
                                 ValueRange{cSatIdx, c1});
            // Rounding mode:
            //  - conv_even (12) for bf16 matmul: eliminates systematic
            //    negative bias from floor rounding in BFP16 arithmetic,
            //    matching ::aie::set_rounding(aie::rounding_mode::conv_even)
            //    used in external C++ matmul kernels.
            //  - positive_inf (9) for integer SRS (shift-round-saturate on
            //    integer data, e.g., i32→i8), unless the core has a bf16
            //    matmul.
            //  - conv_even (12) for float-only SRS (f32→bf16), matching the
            //    round-to-nearest-even semantics of arith.truncf.
            //  - the rounding an SRS asks for, when one does.
            int roundingMode = hasIntegerSRS && !hasBF16Matmul ? 9 : 12;
            if (askedRounding)
              roundingMode = aieRoundingMode(*askedRounding);
            auto cRndIdx = arith::ConstantOp::create(
                rewriter, loc, rewriter.getI32IntegerAttr(rndRegIdx));
            auto cRoundingMode = arith::ConstantOp::create(
                rewriter, loc, rewriter.getI32IntegerAttr(roundingMode));
            func::CallOp::create(rewriter, loc, ctrlRegFunc,
                                 ValueRange{cRndIdx, cRoundingMode});
          }
        }
      }
    }

    if (auto it = aie4EntryModes.find(op); it != aie4EntryModes.end())
      emitAIE4CoreEntryModes(coreFunc, it->second, module, rewriter);

    // Rewrite the AIE.end() op
    coreFunc.getBody().walk([&](Operation *childOp) {
      rewriter.setInsertionPointAfter(childOp);

      if (isa<EndOp>(childOp)) {
        func::ReturnOp::create(rewriter, childOp->getLoc(), ValueRange({}));
        rewriter.eraseOp(childOp);
      }
    });

    rewriter.eraseOp(op);
    return success();
  }
};

// Lower AIE.event to llvm.aie.event intrinsic
struct AIEEventOpToStdLowering : OpConversionPattern<EventOp> {
  using OpConversionPattern::OpConversionPattern;
  ModuleOp &module;

  AIEEventOpToStdLowering(MLIRContext *context, ModuleOp &m,
                          PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit), module(m) {}

  LogicalResult
  matchAndRewrite(EventOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto device = op->getParentOfType<DeviceOp>();
    std::string funcName;
    SmallVector<Value, 1> args;
    AIEArch arch = device.getTargetModel().getTargetArch();
    switch (arch) {
    case AIEArch::AIE1:
      funcName = "llvm.aie.event" + std::to_string(op.getVal());
      break;
    case AIEArch::AIE2:
    case AIEArch::AIE2p:
    case AIEArch::AIE4:
      funcName = getIntrinsicPrefix(arch) + "event";
      args.push_back(arith::ConstantOp::create(
          rewriter, op.getLoc(), rewriter.getI32Type(),
          rewriter.getI32IntegerAttr(op.getVal())));
      break;
    case AIEArch::AIE2ps:
      return op.emitOpError("has no core lowering for ")
             << stringifyAIEArch(arch);
    }
    auto eventFunc = module.lookupSymbol<func::FuncOp>(funcName);
    if (!eventFunc)
      return op.emitOpError("Could not find the intrinsic function ")
             << funcName;
    func::CallOp::create(rewriter, op.getLoc(), eventFunc, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct AIECoreToStandardPass
    : xilinx::AIE::impl::AIECoreToStandardBase<AIECoreToStandardPass> {
  AIECoreToStandardPass() = default;
  explicit AIECoreToStandardPass(const AIECoreToStandardOptions &options) {
    deviceName = options.deviceName;
    tileCol = options.tileCol;
    tileRow = options.tileRow;
  }

  void runOnOperation() override {

    ModuleOp m = getOperation();
    OpBuilder builder = OpBuilder::atBlockEnd(m.getBody());

    DeviceOp deviceOp = DeviceOp::getForSymbolInModuleOrError(m, deviceName);
    if (!deviceOp) {
      return signalPassFailure();
    }
    const auto &targetModel = deviceOp.getTargetModel();

    // Copy data layout attribute from DeviceOp to ModuleOp if present
    if (auto dlAttr = deviceOp->getAttr(DLTIDialect::kDataLayoutAttrName)) {
      m->setAttr(DLTIDialect::kDataLayoutAttrName, dlAttr);
    }

    // Ensure that we don't have an incorrect target triple.  This may override
    // some bogus target triple in the original mlir.
    m->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
               builder.getStringAttr(
                   getArchTargetTriple(targetModel.getTargetArch())));

    DenseMap<Operation *, SmallVector<BufferOp, 4>> tileToBuffers;

    // Populate intrinsic functions
    // Intrinsic information:
    // peano/llvm-project/llvm/lib/Target/AIE/AIEInstrInfo.td Also take a look
    // at the tests: peano/llvm-project/llvm/test/CodeGen/AIE
    builder.setInsertionPointToStart(m.getBody());
    declareAIEIntrinsics(targetModel.getTargetArch(), builder);

    IRMapping mapper;
    ConversionTarget target(getContext());
    target.addLegalDialect<func::FuncDialect>();
    target.addLegalDialect<cf::ControlFlowDialect>();
    target.addLegalDialect<memref::MemRefDialect>();
    target.addLegalDialect<VectorDialect>();
    target.addLegalDialect<aievec::AIEVecDialect>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<ub::UBDialect>();
    target.addLegalDialect<math::MathDialect>();
    target.addLegalDialect<index::IndexDialect>();
    target.addLegalDialect<ptr::PtrDialect>();
    // A core body may already hold LLVM ops: aie.dma_push_queue lowers to the
    // stores that push a task before the body is outlined.
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addLegalOp<func::FuncOp, ModuleOp, UnrealizedConversionCastOp>();
    // Ops this pass lowers must be illegal: a failed rewrite of an op with
    // unknown legality is silently left in place.
    // A core that is not exported is erased, so its ops are left alone.
    target.addIllegalOp<BufferOp>();
    target.addDynamicallyLegalOp<PutStreamOp, GetStreamOp, PutCascadeOp,
                                 GetCascadeOp, DebugOp, UseLockOp, EventOp>(
        [col = static_cast<int>(tileCol),
         row = static_cast<int>(tileRow)](Operation *op) {
          auto core = op->getParentOfType<CoreOp>();
          return core && ((row != core.rowIndex() && row != -1) ||
                          (col != core.colIndex() && col != -1));
        });

    RewritePatternSet patterns(&getContext());
    patterns.add<AIEPutStreamToStdLowering, AIEGetStreamToStdLowering,
                 AIEPutCascadeToStdLowering, AIEGetCascadeToStdLowering,
                 AIEDebugOpToStdLowering, AIEUseLockToStdLowering,
                 AIEEventOpToStdLowering>(m.getContext(), m);

    patterns.add<AIEBufferToStandard>(m.getContext(), m, /*benefit*/ 1);
    if (failed(applyPartialConversion(deviceOp, target, std::move(patterns))))
      return signalPassFailure();

    // Unselected cores are erased, not outlined.
    int col = static_cast<int>(tileCol);
    int row = static_cast<int>(tileRow);
    for (CoreOp core : deviceOp.getOps<CoreOp>()) {
      if (!isExportedCore(core, col, row))
        continue;
      if (failed(sinkOutsideValuesIntoCore(core)))
        return signalPassFailure();
    }

    // AIE4: check every exported core, then drop the statements from all of
    // the device's code. A function shared by several cores is stripped only
    // after all of them are checked, and device code that no exported core
    // reaches does not run in this output.
    DenseMap<Operation *, AIE4CoreEntryModes> aie4EntryModes;
    if (targetModel.getTargetArch() == AIEArch::AIE4) {
      bool failedCheck = false;
      for (CoreOp core : deviceOp.getOps<CoreOp>()) {
        if (!isExportedCore(core, col, row))
          continue;
        FailureOr<AIE4CoreEntryModes> modes = scanAIE4CoreEntryModes(core);
        if (failed(modes)) {
          failedCheck = true;
          continue;
        }
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        aie4EntryModes[core] = *modes;
      }
      if (failedCheck)
        return signalPassFailure();
      deviceOp.walk([](Operation *op) { aievec::dropAIE4StatedModes(op); });
    }

    RewritePatternSet outlinePatterns(&getContext());
    outlinePatterns.add<AIECoreToStandardFunc>(m.getContext(), m, mapper,
                                               tileToBuffers, aie4EntryModes,
                                               /*benefit*/ 1, tileCol, tileRow);
    // Otherwise a core whose outlined body does not legalize is dropped.
    target.addIllegalOp<CoreOp>();
    if (failed(applyPartialConversion(deviceOp, target,
                                      std::move(outlinePatterns))))
      return signalPassFailure();

    // Preserve device symbols referenced by the outlined code.
    outlineOps<memref::GlobalOp>(deviceOp);
    bool isAIE4 = targetModel.getTargetArch() == AIEArch::AIE4;
    outlineFuncs(deviceOp, m, isAIE4);
    if (isAIE4 && failed(outlineLLVMFuncs(deviceOp, m)))
      return signalPassFailure();

    RewritePatternSet removepatterns(&getContext());
    removepatterns.add<
        AIEOpRemoval<DeviceOp>, AIEOpRemoval<TileOp>, AIEOpRemoval<FlowOp>,
        AIEOpRemoval<MemOp>, AIEOpRemoval<ShimDMAOp>, AIEOpRemoval<ShimMuxOp>,
        AIEOpRemoval<SwitchboxOp>, AIEOpRemoval<LockOp>, AIEOpRemoval<BufferOp>,
        AIEOpRemoval<ExternalBufferOp>, AIEOpRemoval<ShimDMAAllocationOp>,
        AIEOpRemoval<CascadeFlowOp>, AIEOpRemoval<ConfigureCascadeOp>>(
        m.getContext(), m);

    if (failed(applyPartialConversion(m, target, std::move(removepatterns))))
      return signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>> AIE::createAIECoreToStandardPass() {
  return std::make_unique<AIECoreToStandardPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
AIE::createAIECoreToStandardPass(const AIECoreToStandardOptions &options) {
  return std::make_unique<AIECoreToStandardPass>(options);
}
