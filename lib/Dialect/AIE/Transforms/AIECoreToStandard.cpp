//===- AIECoreToStandard.cpp ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIECoreSymbols.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEBufferAllocation.h"
#include "aie/Dialect/AIE/Transforms/AIECoreRounding.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEVec/IR/AIEVecDialect.h"
#include "aie/Dialect/AIEVec/IR/AIEVecOps.h"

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
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"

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
  };
  return functions;
}

static constexpr StringLiteral kSetCtrlReg = "llvm.aie4.set.ctrl.reg";

static bool isPlainDeclaration(func::FuncOp f) {
  return f.isExternal() && f->getDiscardableAttrDictionary().empty() &&
         !f.getArgAttrs() && !f.getResAttrs() && !f.getNoInline() &&
         !f.getDltiAttr();
}

// Core-entry calls must use the dialect of an existing declaration. If the
// module and device use different dialects, keep the LLVM declaration and
// convert direct func.call users of the plain func.func declaration.
static LogicalResult prepareAIE4SetCtrlReg(ModuleOp module, DeviceOp device) {
  OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
  Type i32 = builder.getI32Type();
  auto type = builder.getFunctionType({i32, i32}, {});
  Operation *outer = module.lookupSymbol(kSetCtrlReg);
  Operation *inner = SymbolTable::lookupSymbolIn(device, kSetCtrlReg);
  for (Operation *op : {outer, inner}) {
    if (!op)
      continue;
    if (auto f = dyn_cast<func::FuncOp>(op)) {
      if (f.isExternal() && f.getFunctionType() == type)
        continue;
    } else if (auto f = dyn_cast<LLVM::LLVMFuncOp>(op)) {
      auto llvmType = LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(builder.getContext()), {i32, i32});
      if (f.isExternal() && f.getFunctionType() == llvmType &&
          f.getCConv() == LLVM::cconv::CConv::C)
        continue;
    }
    return op->emitOpError("expected a declaration of @llvm.aie4.set.ctrl.reg "
                           "with signature (i32, i32) -> ()");
  }
  if (!outer && !inner) {
    func::FuncOp::create(builder, builder.getUnknownLoc(), kSetCtrlReg, type)
        .setPrivate();
    return success();
  }
  if (!outer) {
    inner->moveBefore(device);
    return success();
  }
  if (!inner)
    return success();
  if (outer->getName() == inner->getName()) {
    if (outer->getAttrDictionary() != inner->getAttrDictionary())
      return inner->emitOpError(
          "conflicting declarations of @llvm.aie4.set.ctrl.reg");
    inner->erase();
    return success();
  }

  auto f = cast<func::FuncOp>(isa<func::FuncOp>(outer) ? outer : inner);
  auto decl = cast<LLVM::LLVMFuncOp>(f == outer ? inner : outer);
  auto uses = SymbolTable::getSymbolUses(f, f->getParentOp());
  if (!uses || !isPlainDeclaration(f))
    return f.emitOpError("cannot merge with the LLVM declaration");
  SmallVector<func::CallOp> calls;
  for (const auto &use : *uses) {
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call || call.getCallee() != kSetCtrlReg ||
        call->getAttrs().size() != 1)
      return use.getUser()->emitOpError(
          "expected a plain direct call to @llvm.aie4.set.ctrl.reg");
    calls.push_back(call);
  }
  for (auto call : calls) {
    builder.setInsertionPoint(call);
    LLVM::CallOp::create(builder, call.getLoc(), decl, call.getOperands());
    call.erase();
  }
  f.erase();
  if (decl->getParentOp() == device)
    decl->moveBefore(device);
  return success();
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

// A function that rounds in a mode of its own saves the caller's at entry,
// sets its own and restores the caller's at each return. It is not inlined:
// a switch inside a loop body is not kept.
static LogicalResult setFunctionRoundingModes(
    const llvm::MapVector<func::FuncOp, arith::RoundingMode> &ownModes,
    DeviceOp device, ModuleOp module, AIEArch arch) {
  if (ownModes.empty())
    return success();
  if (arch != AIEArch::AIE2 && arch != AIEArch::AIE2p) {
    func::FuncOp f = ownModes.front().first;
    return f.emitOpError("rounds in another mode than its caller, which has "
                         "no lowering for ")
           << stringifyAIEArch(arch);
  }
  StringRef prefix = arch == AIEArch::AIE2p ? "llvm.aie2p" : "llvm.aie2";
  int rndRegIdx = arch == AIEArch::AIE2p ? 1 : 6;
  MLIRContext *ctx = module.getContext();
  Type i32 = IntegerType::get(ctx, 32);
  // The device's declaration, which outlining moves out, else the module's;
  // null, with an error, if that one has another type.
  auto declare = [&](StringRef suffix, FunctionType type) -> func::FuncOp {
    std::string name = (prefix + suffix).str();
    auto f = device.lookupSymbol<func::FuncOp>(name);
    if (!f)
      f = module.lookupSymbol<func::FuncOp>(name);
    if (!f) {
      OpBuilder b = OpBuilder::atBlockBegin(module.getBody());
      f = func::FuncOp::create(b, module.getLoc(), name, type);
      f.setPrivate();
    }
    if (f.getFunctionType() != type) {
      f.emitOpError("is not of type ") << type;
      return nullptr;
    }
    return f;
  };
  func::FuncOp getFunc =
      declare(".get.ctrl.reg", FunctionType::get(ctx, {i32}, {i32}));
  func::FuncOp setFunc =
      declare(".set.ctrl.reg", FunctionType::get(ctx, {i32, i32}, {}));
  if (!getFunc || !setFunc)
    return failure();
  for (auto [f, mode] : ownModes) {
    if (f.isExternal())
      continue;
    OpBuilder b = OpBuilder::atBlockBegin(&f.getBody().front());
    Location loc = f.getLoc();
    Value reg =
        arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(rndRegIdx));
    Value saved =
        func::CallOp::create(b, loc, getFunc, ValueRange{reg}).getResult(0);
    Value value = arith::ConstantOp::create(
        b, loc, b.getI32IntegerAttr(aieRoundingMode(mode)));
    func::CallOp::create(b, loc, setFunc, ValueRange{reg, value});
    f.walk([&](func::ReturnOp ret) {
      b.setInsertionPoint(ret);
      func::CallOp::create(b, ret.getLoc(), setFunc, ValueRange{reg, saved});
    });
    f->removeAttr("llvm.always_inline");
    if (auto passthrough = f->getAttrOfType<ArrayAttr>("llvm.passthrough")) {
      SmallVector<Attribute> kept;
      for (Attribute a : passthrough)
        if (auto str = dyn_cast<StringAttr>(a); !str || str != "alwaysinline")
          kept.push_back(a);
      f->setAttr("llvm.passthrough", ArrayAttr::get(ctx, kept));
    }
    f->setAttr("llvm.no_inline", UnitAttr::get(ctx));
  }
  return success();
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
// `mergeDecls` (AIE4), drop plain declarations that already exist in the
// module with the same type. Calls refer to them by name.
static void outlineFuncs(DeviceOp device, ModuleOp module, bool mergeDecls) {
  SmallVector<func::FuncOp, 16> funcs;
  for (func::FuncOp f : device.getOps<func::FuncOp>())
    funcs.push_back(f);

  for (func::FuncOp f : funcs) {
    auto existing = module.lookupSymbol<func::FuncOp>(f.getSymNameAttr());
    if (mergeDecls && existing && existing.isExternal() &&
        existing.getFunctionType() == f.getFunctionType() &&
        isPlainDeclaration(f))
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

// The alignment a buffer's global can promise, as bufferBaseAlignBytes.
static IntegerAttr bufferGlobalAlignment(OpBuilder &builder, BufferOp buffer) {
  uint64_t align = bufferBaseAlignBytes(buffer);
  if (align <= 1)
    return nullptr;
  return builder.getI64IntegerAttr(align);
}

// A memref.alloca without an alignment gets that of its element type, so the
// vector accesses to it are split like those to an unaligned buffer. Give a
// stack array that holds a full vector the vector alignment, as a buffer gets:
// it is no stricter than the stack alignment of any AIE target, so the frame
// needs no realignment.
static void alignStackArrays(DeviceOp device) {
  TileMemoryLimits limits =
      tileMemoryLimits(device.getTargetModel(), AIETileType::CoreTile);
  uint64_t vecAlign = limits.maxVecAlignBits / 8;
  device.walk([&](memref::AllocaOp alloca) {
    MemRefType type = alloca.getType();
    Type elt = type.getElementType();
    uint64_t eltBits = 0;
    if (auto vec = dyn_cast<VectorType>(elt)) {
      if (vec.getElementType().isIntOrFloat())
        eltBits = vec.getNumElements() *
                  static_cast<uint64_t>(vec.getElementTypeBitWidth());
    } else if (elt.isIntOrFloat()) {
      eltBits = elt.getIntOrFloatBitWidth();
    } else if (elt.isIndex()) {
      eltBits = 32;
    }
    // An array smaller than a vector, or of an unknown size, keeps its
    // alignment.
    if (eltBits == 0 || !type.hasStaticShape() ||
        type.getNumElements() * eltBits < limits.maxVecAlignBits)
      return;
    if (alloca.getAlignment().value_or(0) >= vecAlign)
      return;
    alloca.setAlignment(vecAlign);
  });
}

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
                             bufferGlobalAlignment(rewriter, buffer));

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

// AIE4 core-entry writes in register order (see aie.core for defaults).
// Leave sign registers and those Peano sets before each use alone.
using AIE4EntryModes =
    SmallVector<std::pair<aievec::AIE4ModeRegister, int32_t>, 6>;

static constexpr StringLiteral kAIE4ModesAttrName = "aie4.modes";

// The value `attr` gives `reg` in an aie4.modes dictionary: an
// #aievec.aie4_rnd for crRnd and crVecRnd, an #aievec.aie4_sat for crSat and
// crVecSat, and an i32 that fits the two-bit crFPConvSat or one-bit crFPOrder.
static std::optional<int32_t>
getAIE4ModeValue(CoreOp core, aievec::AIE4ModeRegister reg, Attribute attr) {
  StringRef expected;
  switch (reg) {
  case aievec::AIE4ModeRegister::crRnd:
  case aievec::AIE4ModeRegister::crVecRnd:
    if (auto mode = dyn_cast<aievec::AIE4RoundingModeAttr>(attr))
      return static_cast<int32_t>(mode.getValue());
    expected = "an #aievec.aie4_rnd rounding mode";
    break;
  case aievec::AIE4ModeRegister::crSat:
  case aievec::AIE4ModeRegister::crVecSat:
    if (auto mode = dyn_cast<aievec::AIE4SaturationModeAttr>(attr))
      return static_cast<int32_t>(mode.getValue());
    expected = "an #aievec.aie4_sat saturation mode";
    break;
  case aievec::AIE4ModeRegister::crFPConvSat:
  case aievec::AIE4ModeRegister::crFPOrder: {
    int64_t max = reg == aievec::AIE4ModeRegister::crFPConvSat ? 3 : 1;
    if (auto value = dyn_cast<IntegerAttr>(attr);
        value && value.getType().isSignlessInteger(32) && value.getInt() >= 0 &&
        value.getInt() <= max)
      return static_cast<int32_t>(value.getInt());
    expected = max == 3 ? "an i32 from 0 to 3" : "an i32, 0 or 1";
    break;
  }
  }
  core.emitOpError("'") << kAIE4ModesAttrName << "' sets "
                        << aievec::stringifyAIE4ModeRegister(reg) << " to "
                        << attr << ", but expects " << expected;
  return std::nullopt;
}

// The entry modes of an AIE4 core: the defaults, with any values its
// aie4.modes dictionary gives.
static LogicalResult getAIE4EntryModes(CoreOp core, AIE4EntryModes &modes) {
  using aievec::AIE4ModeRegister;
  auto nearestEven = static_cast<int32_t>(aievec::AIE4RoundingMode::ConvEven);
  auto truncate = static_cast<int32_t>(aievec::AIE4SaturationMode::Truncate);
  modes = {{AIE4ModeRegister::crVecSat, truncate},
           {AIE4ModeRegister::crVecRnd, nearestEven},
           {AIE4ModeRegister::crFPConvSat, 0},
           {AIE4ModeRegister::crSat, truncate},
           {AIE4ModeRegister::crRnd, nearestEven},
           {AIE4ModeRegister::crFPOrder, 0}};
  Attribute attr = core->getAttr(kAIE4ModesAttrName);
  if (!attr)
    return success();
  auto dict = dyn_cast<DictionaryAttr>(attr);
  if (!dict)
    return core.emitOpError("'")
           << kAIE4ModesAttrName
           << "' must be a dictionary of mode register values, got " << attr;
  for (NamedAttribute entry : dict) {
    std::optional<AIE4ModeRegister> reg =
        aievec::symbolizeAIE4ModeRegister(entry.getName().getValue());
    if (!reg)
      return core.emitOpError("'")
             << kAIE4ModesAttrName << "' names " << entry.getName()
             << ", which is not crRnd, crSat, crVecRnd, crVecSat, "
                "crFPConvSat or crFPOrder";
    std::optional<int32_t> value =
        getAIE4ModeValue(core, *reg, entry.getValue());
    if (!value)
      return failure();
    for (auto &[modeReg, modeValue] : modes)
      if (modeReg == *reg)
        modeValue = *value;
  }
  return success();
}

static void emitAIE4CoreEntryModes(func::FuncOp coreFunc,
                                   const AIE4EntryModes &modes, ModuleOp module,
                                   ConversionPatternRewriter &rewriter) {
  Operation *setCtrlReg = module.lookupSymbol(kSetCtrlReg);
  assert(setCtrlReg && "AIE4 intrinsics are declared before outlining");
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&coreFunc.getBody().front());
  Location loc = coreFunc.getLoc();
  for (auto [reg, value] : modes) {
    Value r = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(static_cast<int32_t>(reg)));
    Value v = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getI32IntegerAttr(value));
    if (auto f = dyn_cast<LLVM::LLVMFuncOp>(setCtrlReg))
      LLVM::CallOp::create(rewriter, loc, f, ValueRange{r, v});
    else
      func::CallOp::create(rewriter, loc, cast<func::FuncOp>(setCtrlReg),
                           ValueRange{r, v});
  }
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
  // The entry modes of each exported AIE4 core.
  const DenseMap<Operation *, AIE4EntryModes> &aie4EntryModes;
  const DenseMap<Operation *, CoreRounding> &coreRounding;
  int tileCol = 0;
  int tileRow = 0;

  AIECoreToStandardFunc(
      MLIRContext *context, ModuleOp &m, IRMapping &mapper,
      DenseMap<Operation *, SmallVector<BufferOp, 4>> &tileToBuffers,
      const DenseMap<Operation *, AIE4EntryModes> &aie4EntryModes,
      const DenseMap<Operation *, CoreRounding> &coreRounding,
      PatternBenefit benefit = 1, int tileCol = 1, int tileRow = 1)
      : OpConversionPattern(context, benefit), module(m), mapper(mapper),
        tileToBuffers(tileToBuffers), aie4EntryModes(aie4EntryModes),
        coreRounding(coreRounding), tileCol(tileCol), tileRow(tileRow) {}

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
    auto device = op->getParentOfType<DeviceOp>();
    // AIE4 cores write their own modes below; the ops scanned for are
    // AIE2-family ones. The ops may sit in a func the core calls.
    CoreRounding rounding = coreRounding.lookup(op);
    if (rounding.rounds()) {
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
            int satRegIdx =
                (arch == AIEArch::AIE2p && rounding.needsSaturation) ? 0 : 9;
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
            int roundingMode = rounding.mode();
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
    if (targetModel.getTargetArch() == AIEArch::AIE4 &&
        failed(prepareAIE4SetCtrlReg(m, deviceOp)))
      return signalPassFailure();

    alignStackArrays(deviceOp);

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

    DenseMap<Operation *, AIE4EntryModes> aie4EntryModes;
    bool isAIE4 = targetModel.getTargetArch() == AIEArch::AIE4;
    bool failedModes = false;
    for (CoreOp core : deviceOp.getOps<CoreOp>()) {
      if (!isExportedCore(core, col, row))
        continue;
      if (!isAIE4) {
        if (core->hasAttr(kAIE4ModesAttrName)) {
          core.emitOpError("'")
              << kAIE4ModesAttrName << "' applies only to AIE4 cores";
          failedModes = true;
        }
        continue;
      }
      if (failed(getAIE4EntryModes(core, aie4EntryModes[core])))
        failedModes = true;
    }
    if (failedModes)
      return signalPassFailure();

    // The cores' modes, and the functions that run in a mode of their own.
    DenseMap<Operation *, CoreRounding> coreRounding;
    llvm::MapVector<func::FuncOp, arith::RoundingMode> ownModes;
    for (CoreOp core : deviceOp.getOps<CoreOp>()) {
      if (isAIE4 || !isExportedCore(core, col, row))
        continue;
      if (failed(
              planCoreRounding(core, deviceOp, coreRounding[core], ownModes)))
        return signalPassFailure();
    }
    if (failed(setFunctionRoundingModes(ownModes, deviceOp, m,
                                        targetModel.getTargetArch())))
      return signalPassFailure();

    RewritePatternSet outlinePatterns(&getContext());
    outlinePatterns.add<AIECoreToStandardFunc>(
        m.getContext(), m, mapper, tileToBuffers, aie4EntryModes, coreRounding,
        /*benefit*/ 1, tileCol, tileRow);
    // Otherwise a core whose outlined body does not legalize is dropped.
    target.addIllegalOp<CoreOp>();
    if (failed(applyPartialConversion(deviceOp, target,
                                      std::move(outlinePatterns))))
      return signalPassFailure();

    // Preserve device symbols referenced by the outlined code.
    outlineOps<memref::GlobalOp>(deviceOp);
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
