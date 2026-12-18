//===- BdLowering.cpp -------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIEX/Utils/BdLowering.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Utils/DmaQueueModel.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <numeric>

using namespace mlir;

namespace xilinx::AIEX {

//===----------------------------------------------------------------------===//
// SsaStridePolicy: arith-emitting mirror of ConstStridePolicy.
//
// Arithmetic is i64, like ConstStridePolicy. Operands arrive zero-extended, so
// the comparisons are unsigned; a negative runtime value reads as a huge one,
// which the host-side guards in encodeBdCommon reject before the encoded
// fields are used.
//===----------------------------------------------------------------------===//

Value SsaStridePolicy::cst(int64_t c) const {
  return arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(c));
}

Value SsaStridePolicy::mul(Value v, int64_t c) const {
  return builder.createOrFold<arith::MulIOp>(loc, v, cst(c));
}

Value SsaStridePolicy::div(Value v, int64_t c) const {
  // Hardware granularity scaling is exact (verifier/guards enforce
  // divisibility).
  return builder.createOrFold<arith::DivUIOp>(loc, v, cst(c));
}

Value SsaStridePolicy::sub(Value v, int64_t c) const {
  return builder.createOrFold<arith::SubIOp>(loc, v, cst(c));
}

Value SsaStridePolicy::selectGT1(Value cond, Value t, Value e) const {
  Value gt = builder.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                                 cond, cst(1));
  return builder.createOrFold<arith::SelectOp>(loc, gt, t, e);
}

Value SsaStridePolicy::selectGT0(Value cond, Value t, Value e) const {
  Value gt = builder.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                                 cond, cst(0));
  return builder.createOrFold<arith::SelectOp>(loc, gt, t, e);
}

Value SsaStridePolicy::selectLt(Value a, Value b, Value t, Value e) const {
  Value lt =
      builder.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, a, b);
  return builder.createOrFold<arith::SelectOp>(loc, lt, t, e);
}

//===----------------------------------------------------------------------===//
// Host-side guards.
//===----------------------------------------------------------------------===//

LogicalResult emitRuntimeCheck(OpBuilder &builder, Location loc, Value cond,
                               const Twine &message) {
  if (auto c = getConstantIntValue(cond)) {
    if (*c)
      return success();
    return emitError(loc) << message;
  }
  cf::AssertOp::create(builder, loc, cond, builder.getStringAttr(message));
  return success();
}

void eraseDeadArith(Operation *root) {
  root->walk<WalkOrder::PostOrder, ReverseIterator>([](Operation *op) {
    if (isa<arith::ArithDialect>(op->getDialect()) && isOpTriviallyDead(op))
      op->erase();
  });
}

namespace {

// Folding unsigned i64 arithmetic for building guard conditions: over
// constant operands a condition folds to a constant, which emitRuntimeCheck
// drops (true) or reports at compile time (false).
// Arguments that build ops go in separate statements: C++ leaves their
// evaluation order, and so the emitted op order, to the compiler.
struct GuardBuilder {
  OpBuilder &b;
  Location loc;

  Value cst(uint64_t c) {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr((int64_t)c));
  }
  Value add(Value x, Value y) {
    return b.createOrFold<arith::AddIOp>(loc, x, y);
  }
  Value sub(Value x, uint64_t c) {
    return b.createOrFold<arith::SubIOp>(loc, x, cst(c));
  }
  Value mul(Value x, Value y) {
    return b.createOrFold<arith::MulIOp>(loc, x, y);
  }
  Value both(Value x, Value y) {
    return b.createOrFold<arith::AndIOp>(loc, x, y);
  }
  Value either(Value x, Value y) {
    return b.createOrFold<arith::OrIOp>(loc, x, y);
  }
  Value cmp(arith::CmpIPredicate pred, Value x, Value y) {
    return b.createOrFold<arith::CmpIOp>(loc, pred, x, y);
  }
  Value eq(Value x, Value y) { return cmp(arith::CmpIPredicate::eq, x, y); }
  Value eq(Value x, uint64_t c) { return eq(x, cst(c)); }
  Value ule(Value x, uint64_t c) {
    return cmp(arith::CmpIPredicate::ule, x, cst(c));
  }
  // 1 <= x <= hi as one unsigned compare: x - 1 wraps 0 to UINT64_MAX.
  Value inRange1(Value x, uint64_t hi) { return ule(sub(x, 1), hi - 1); }
  Value multipleOf(Value x, uint64_t d) {
    return eq(b.createOrFold<arith::RemUIOp>(loc, x, cst(d)), 0);
  }
  LogicalResult check(Value cond, const Twine &message) {
    return emitRuntimeCheck(b, loc, cond, message);
  }
};

} // namespace

Value getAsI64(OpBuilder &builder, Location loc, OpFoldResult ofr) {
  Type i64 = builder.getI64Type();
  if (auto c = getConstantIntValue(ofr))
    return Value(
        arith::ConstantOp::create(builder, loc, IntegerAttr::get(i64, *c)));
  Value v = cast<Value>(ofr);
  if (v.getType().isIndex())
    return Value(arith::IndexCastUIOp::create(builder, loc, i64, v));
  unsigned bits = v.getType().getIntOrFloatBitWidth();
  if (bits < 64)
    return Value(arith::ExtUIOp::create(builder, loc, i64, v));
  if (bits > 64) {
    GuardBuilder g{builder, loc};
    Value max = arith::ConstantOp::create(
        builder, loc,
        IntegerAttr::get(v.getType(), APInt::getMaxValue(64).zext(bits)));
    if (failed(g.check(g.cmp(arith::CmpIPredicate::ule, v, max),
                       "a runtime DMA operand does not fit in 64 bits")))
      return {};
    return Value(arith::TruncIOp::create(builder, loc, i64, v));
  }
  return v;
}

//===----------------------------------------------------------------------===//
// Layout helpers.
//===----------------------------------------------------------------------===//

Value getAsValue(OpBuilder &builder, Location loc, OpFoldResult ofr,
                 Type intType) {
  if (auto constVal = getConstantIntValue(ofr))
    return arith::ConstantOp::create(builder, loc,
                                     IntegerAttr::get(intType, *constVal));
  Value val = cast<Value>(ofr);
  if (val.getType() != intType) {
    if (val.getType().isIndex())
      return arith::IndexCastUIOp::create(builder, loc, intType, val);
    unsigned valBits = val.getType().getIntOrFloatBitWidth();
    unsigned tgtBits = intType.getIntOrFloatBitWidth();
    if (valBits > tgtBits)
      val = arith::TruncIOp::create(builder, loc, intType, val);
    else
      val = arith::ExtUIOp::create(builder, loc, intType, val);
  }
  return val;
}

Value buildArgPlusValue(OpBuilder &builder, Location loc,
                        ArrayRef<OpFoldResult> elementOffsets,
                        ArrayRef<OpFoldResult> strides, int64_t elemWidthBytes,
                        int64_t baseByteOffset, uint32_t granuleBytes) {
  auto i32ty = builder.getIntegerType(32);

  // Fast path: everything constant -> fold to one arith.constant, matching the
  // static lowering byte-for-byte.
  bool allConst = llvm::all_of(elementOffsets,
                               [](OpFoldResult o) {
                                 return getConstantIntValue(o).has_value();
                               }) &&
                  llvm::all_of(strides, [](OpFoldResult s) {
                    return getConstantIntValue(s).has_value();
                  });
  if (allConst) {
    int64_t bytes = baseByteOffset;
    for (auto [o, s] : llvm::zip(elementOffsets, strides)) {
      auto oc = getConstantIntValue(o);
      auto sc = getConstantIntValue(s);
      if (!oc || !sc)
        llvm::reportFatalInternalError("an offset or stride is not constant");
      bytes += (*oc) * (*sc) * elemWidthBytes;
    }
    if (bytes > std::numeric_limits<uint32_t>::max() || bytes < 0)
      return Value(arith::ConstantOp::create(
          builder, loc, IntegerAttr::get(builder.getIntegerType(64), bytes)));
    return Value(arith::ConstantOp::create(builder, loc,
                                           IntegerAttr::get(i32ty, bytes)));
  }

  // Runtime path, in i64: sum(offset[i] * stride[i]) * elemWidthBytes + base.
  // The range is the bounds guard's job (guardWithinHostBuffer); the patch
  // itself only needs the granule alignment the static verifier checks.
  GuardBuilder g{builder, loc};
  Value acc = g.cst(0);
  // A byte offset every term is a multiple of; when it is a whole granule the
  // alignment guard is statically true.
  uint64_t knownMultiple = (uint64_t)baseByteOffset;
  for (auto [o, s] : llvm::zip(elementOffsets, strides)) {
    Value ov = getAsI64(builder, loc, o);
    Value sv = getAsI64(builder, loc, s);
    if (!ov || !sv)
      return {};
    acc = g.add(acc, g.mul(ov, sv));
    uint64_t factor = (uint64_t)elemWidthBytes;
    for (OpFoldResult f : {o, s})
      if (auto c = getConstantIntValue(f))
        factor *= (uint64_t)*c;
    knownMultiple = std::gcd(knownMultiple, factor);
  }
  acc = g.mul(acc, g.cst(elemWidthBytes));
  if (baseByteOffset != 0)
    acc = g.add(acc, g.cst(baseByteOffset));
  if (granuleBytes > 1 && knownMultiple % granuleBytes != 0 &&
      failed(g.check(g.eq(builder.createOrFold<arith::AndIOp>(
                              loc, acc, g.cst(granuleBytes - 1)),
                          0),
                     "a runtime DMA offset is not " + Twine(granuleBytes) +
                         "-byte aligned")))
    return {};
  return acc;
}

LogicalResult guardWithinHostBuffer(
    OpBuilder &builder, Location loc, BaseMemRefType hostBufferType,
    int64_t baseByteOffset, int64_t elemWidthBytes,
    ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> offsetStrides,
    ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides) {
  if (elemWidthBytes <= 0)
    return emitError(loc) << "a transfer with runtime offsets, sizes or "
                             "strides needs a whole-byte element type";
  // Elements addressable past the base offset. Capped at 2^32 so every term
  // below is a product of two values under 2^32 and no sum can wrap 64 bits.
  constexpr uint64_t kMaxElems = 1ULL << 32;
  uint64_t cap = kMaxElems;
  if (hostBufferType.hasStaticShape()) {
    int64_t bytes = hostBufferType.getNumElements() *
                    (int64_t)hostBufferType.getElementTypeBitWidth() / 8;
    cap = bytes > baseByteOffset
              ? std::min<uint64_t>((bytes - baseByteOffset) / elemWidthBytes,
                                   kMaxElems)
              : 0;
  }
  if (cap == 0)
    return emitError(loc) << "DMA transfer starts past the end of its host "
                             "buffer";

  // The furthest element touched is sum(offset_k * offsetStride_k) +
  // sum((size_i - 1) * stride_i); it must be below `cap`. A term is in range
  // only if both factors are (a zero factor makes the other irrelevant), which
  // also keeps the product below 2^64. The running sum must not wrap either:
  // where the terms' bounds could take it past 2^64, it is checked against
  // `cap` before the next term is added, which leaves room for any term.
  GuardBuilder g{builder, loc};
  Value ok, sum = g.cst(0);
  uint64_t sumMax = 0; // bound on `sum` wherever `ok` holds
  auto bound = [&](OpFoldResult v) {
    std::optional<int64_t> c = getConstantIntValue(v);
    return c ? std::min<uint64_t>((uint64_t)*c, cap - 1) : cap - 1;
  };
  auto addTerm = [&](Value c, Value t, uint64_t cMax, uint64_t tMax) {
    Value cZero = g.eq(c, 0);
    Value tFits = g.either(cZero, g.ule(t, cap - 1));
    Value tZero = g.eq(t, 0);
    Value inRange = g.both(tFits, g.either(tZero, g.ule(c, cap - 1)));
    ok = ok ? g.both(ok, inRange) : inRange;
    uint64_t termMax = cMax * tMax;
    if (llvm::SaturatingAdd(sumMax, termMax) ==
        std::numeric_limits<uint64_t>::max()) {
      ok = g.both(ok, g.ule(sum, cap - 1));
      sumMax = cap - 1;
    }
    sum = g.add(sum, g.mul(c, t));
    sumMax += termMax;
  };
  for (auto [o, s] : llvm::zip(offsets, offsetStrides)) {
    Value ov = getAsI64(builder, loc, o);
    Value sv = getAsI64(builder, loc, s);
    if (!ov || !sv)
      return failure();
    addTerm(ov, sv, bound(o), bound(s));
  }
  for (auto [sz, st] : llvm::zip(sizes, strides)) {
    Value szv = getAsI64(builder, loc, sz);
    Value stv = getAsI64(builder, loc, st);
    if (!szv || !stv)
      return failure();
    std::optional<int64_t> szc = getConstantIntValue(sz);
    uint64_t szMax = szc ? (*szc > 0 ? bound(sz) - 1 : 0) : cap - 1;
    addTerm(g.sub(szv, 1), stv, szMax, bound(st));
  }
  Value cond = ok ? g.both(ok, g.ule(sum, cap - 1)) : g.ule(sum, cap - 1);
  return g.check(cond, "a runtime DMA access runs past the end of its " +
                           Twine(cap) + "-element host buffer");
}

Value buildBdWord(OpBuilder &builder, Location loc,
                  ArrayRef<std::tuple<Value, uint32_t, uint32_t>> fields) {
  auto i32ty = builder.getIntegerType(32);
  Value result =
      arith::ConstantOp::create(builder, loc, IntegerAttr::get(i32ty, 0));
  for (auto &[val, mask, shift] : fields) {
    Value masked = val;
    if (mask != 0xFFFFFFFF) {
      auto maskConst = arith::ConstantOp::create(
          builder, loc, IntegerAttr::get(i32ty, (int64_t)(int32_t)mask));
      masked = builder.createOrFold<arith::AndIOp>(loc, masked, maskConst);
    }
    if (shift > 0) {
      auto shiftConst = arith::ConstantOp::create(
          builder, loc, IntegerAttr::get(i32ty, shift));
      masked = builder.createOrFold<arith::ShLIOp>(loc, masked, shiftConst);
    }
    result = builder.createOrFold<arith::OrIOp>(loc, result, masked);
  }
  return result;
}

Value getBdRegisterBase(OpBuilder &builder, Location loc,
                        const AIE::AIETargetModel &targetModel, int tileCol,
                        int tileRow, OpFoldResult bdId, int channel,
                        AIE::DMAChannelDir direction) {
  auto i32ty = builder.getIntegerType(32);
  if (auto c = getConstantIntValue(bdId))
    return createConstantI32(
        builder, loc,
        static_cast<uint32_t>(
            channel >= 0 && targetModel.usesChannelLocalBdIds(tileCol, tileRow,
                                                              direction)
                ? targetModel.getDmaBdAddress(tileCol, tileRow, *c, channel,
                                              direction)
                : targetModel.getDmaBdAddress(tileCol, tileRow, *c)));
  // Runtime bd_id: base + bd_id * bdStride (linear over the channel's pool).
  uint32_t first = channel < 0 ? 0
                               : targetModel
                                     .getBdIdRangeForChannel(tileCol, tileRow,
                                                             channel, direction)
                                     .first;
  uint64_t addrForFirst =
      targetModel.getDmaBdAddress(tileCol, tileRow, first, channel, direction);
  uint64_t bdStride = targetModel.getDmaBdAddress(tileCol, tileRow, first + 1,
                                                  channel, direction) -
                      addrForFirst;
  uint64_t addrForId0 = addrForFirst - first * bdStride;
  Value bdIdVal = getAsValue(builder, loc, bdId, i32ty);
  Value baseVal = createConstantI32(builder, loc, addrForId0);
  Value offsetVal = arith::MulIOp::create(
      builder, loc, bdIdVal, createConstantI32(builder, loc, bdStride));
  return arith::AddIOp::create(builder, loc, baseVal, offsetVal);
}

LogicalResult verifyRuntimeBdTarget(Operation *op,
                                    const AIE::AIETargetModel &targetModel,
                                    int tileCol, int tileRow,
                                    AIE::DMAChannelDir direction) {
  if (AIE::getDMAChannelBundle(direction) == AIE::WireBundle::DMA ||
      targetModel.getDmaBdLayout(tileCol, tileRow, direction))
    return success();
  return op->emitOpError("cannot write a buffer descriptor for a ")
         << AIE::stringifyDMAChannelDir(direction) << " channel of tile ("
         << tileCol << ", " << tileRow << ") from the runtime sequence";
}

bool hasChannelPacketType(const AIE::AIETargetModel &targetModel, int tileCol,
                          int tileRow) {
  const AIE::DmaBdLayout *layout = targetModel.getDmaBdLayout(tileCol, tileRow);
  return layout && !layout->packetType.exists();
}

// Only MM2S channels have a Packet_Type; elsewhere only type 0 is accepted.
static LogicalResult
verifyChannelPacketTypeDirection(Operation *op, int tileCol, int tileRow,
                                 int channel, AIE::DMAChannelDir direction,
                                 uint32_t packetType) {
  if (direction == AIE::DMAChannelDir::MM2S || packetType == 0)
    return success();
  return op->emitOpError("packet type ")
         << packetType << " on " << AIE::stringifyDMAChannelDir(direction)
         << " channel " << channel << " of tile (" << tileCol << ", " << tileRow
         << "): the packet type is a setting of the MM2S channels that "
            "send the packets on this tile";
}

LogicalResult emitChannelPacketType(OpBuilder &builder, Operation *op,
                                    const AIE::AIETargetModel &targetModel,
                                    int tileCol, int tileRow, int channel,
                                    AIE::DMAChannelDir direction,
                                    uint32_t packetType) {
  if (direction != AIE::DMAChannelDir::MM2S)
    return verifyChannelPacketTypeDirection(op, tileCol, tileRow, channel,
                                            direction, packetType);
  std::string ctrlRegName = "DMA_MM2S_" + std::to_string(channel) + "_Ctrl";
  const AIE::RegisterInfo *ctrlReg = targetModel.lookupRegister(
      ctrlRegName, {tileCol, tileRow}, /*isMem=*/true);
  if (!ctrlReg)
    return op->emitOpError("target has no ")
           << ctrlRegName << " register in its register database";
  const AIE::BitFieldInfo *field = ctrlReg->getField("Packet_Type");
  if (!field)
    return op->emitOpError()
           << ctrlRegName
           << " has no Packet_Type field in the register database";
  std::optional<uint32_t> mask = targetModel.getFieldMask(*field);
  std::optional<uint32_t> value =
      targetModel.encodeFieldValue(*field, packetType);
  if (!mask || !value)
    return op->emitOpError("packet type ")
           << packetType << " does not fit the Packet_Type field of "
           << ctrlRegName;
  Location loc = op->getLoc();
  uint32_t ctrlAddr = targetModel.getLocalDmaControlAddress(
      tileCol, tileRow, channel, AIE::DMAChannelDir::MM2S);
  Value addrVal = createConstantI32(builder, loc, ctrlAddr);
  Value dataVal = createConstantI32(builder, loc, *value);
  Value maskVal = createConstantI32(builder, loc, *mask);
  NpuMaskWrite32Op::create(builder, loc, addrVal, dataVal, maskVal, nullptr,
                           builder.getI32IntegerAttr(tileCol),
                           builder.getI32IntegerAttr(tileRow));
  return success();
}

namespace {

// See placeChannelPacketTypeWrites.
class ChannelPacketTypePlacer {
public:
  ChannelPacketTypePlacer(Operation *device, ChannelPacketTypeOwner owner)
      : device(device), tm(AIE::getTargetModel(device)), owner(owner),
        symbols(device) {}

  LogicalResult run() {
    bool anyTile = false;
    device->walk([&](AIE::TileOp tile) {
      anyTile |= hasChannelPacketType(tm, tile.getCol(), tile.getRow());
    });
    if (!anyTile)
      return success();
    if (failed(verifyOps()))
      return failure();
    WalkResult result = device->walk([&](AIE::RuntimeSequenceOp seq) {
      for (Block &block : seq.getBody()) {
        State st;
        if (failed(visitBlock(block, st, /*emit=*/true)))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
  }

private:
  // {col, row, MM2S channel}.
  using Key = std::array<int, 3>;

  // A push on a channel not yet known to have completed.
  struct InFlight {
    Operation *op;
    // One per push executed; copies of a state along paths share it.
    unsigned id;
    bool issuesToken;
    // Whether the transfer takes a packet header from the channel's type.
    bool stamped;
    std::optional<uint32_t> type;
    // Pushed in a loop body: any number of instances may be queued.
    bool repeated = false;
  };
  struct Channel {
    // The type the channel was last given; nullopt when unknown.
    std::optional<uint32_t> type;
    SmallVector<InFlight, 4> inFlight;
  };
  using State = std::map<Key, Channel>;

  struct Effect {
    enum class Kind { None, Push, Await, CtrlWrite };
    Kind kind = Kind::None;
    Key key{};
    bool issuesToken = false;
    bool stamped = false;
    // A raw push stamps whatever type the channel has.
    bool channelType = false;
    std::optional<uint32_t> type;
    bool owned = false;
  };

  std::optional<Key> keyOf(int col, int row, AIE::DMAChannelDir dir,
                           int64_t channel) const {
    if (dir != AIE::DMAChannelDir::MM2S || !hasChannelPacketType(tm, col, row))
      return std::nullopt;
    return Key{col, row, static_cast<int>(channel)};
  }

  std::optional<Key> keyOf(DMAConfigureTaskOp cfg) const {
    AIE::TileOp tile = cfg ? cfg.tryGetTileOp() : nullptr;
    if (!tile)
      return std::nullopt;
    return keyOf(tile.getCol(), tile.getRow(), cfg.getDirection(),
                 cfg.getChannel());
  }

  AIE::ShimDMAAllocationOp allocationOf(SymbolRefAttr sym) {
    auto allocation =
        symbols.lookup<AIE::ShimDMAAllocationOp>(sym.getRootReference());
    return allocation && allocation.getTileOp() ? allocation : nullptr;
  }

  static std::optional<AIE::PacketInfoAttr>
  memcpyPacket(NpuDmaMemcpyNdOp op, AIE::ShimDMAAllocationOp allocation) {
    return op.getPacket() ? op.getPacket() : allocation.getPacket();
  }

  // The per-op checks: the BDs of a task share one type, and only MM2S
  // channels take one other than 0.
  LogicalResult verifyOps() {
    if (owner == ChannelPacketTypeOwner::Tasks) {
      WalkResult result = device->walk([&](DMAConfigureTaskOp cfg) {
        AIE::TileOp tile = cfg.tryGetTileOp();
        if (!tile || !hasChannelPacketType(tm, tile.getCol(), tile.getRow()))
          return WalkResult::advance();
        int col = tile.getCol(), row = tile.getRow();
        std::optional<uint32_t> packetType;
        WalkResult walk = cfg.getBody().walk([&](AIE::DMABDOp bd) {
          auto info =
              bd.getPacket().value_or(cfg.getPacket().value_or(nullptr));
          if (!info)
            return WalkResult::advance();
          uint32_t type = info.getPktType();
          if (packetType && *packetType != type) {
            bd.emitOpError("has packet type ")
                << type << ", but another BD of the task has " << *packetType
                << ": the packet type is a setting of the channel on tile ("
                << col << ", " << row << ")";
            return WalkResult::interrupt();
          }
          packetType = type;
          return WalkResult::advance();
        });
        if (walk.wasInterrupted())
          return WalkResult::interrupt();
        if (!packetType)
          return WalkResult::advance();
        if (failed(verifyChannelPacketTypeDirection(
                cfg, col, row, cfg.getChannel(), cfg.getDirection(),
                *packetType)))
          return WalkResult::interrupt();
        taskTypes[cfg] = *packetType;
        return WalkResult::advance();
      });
      return failure(result.wasInterrupted());
    }
    WalkResult result = device->walk([&](NpuDmaMemcpyNdOp op) {
      AIE::ShimDMAAllocationOp allocation = allocationOf(op.getMetadata());
      if (!allocation)
        return WalkResult::advance();
      AIE::TileOp tile = allocation.getTileOp();
      if (!hasChannelPacketType(tm, tile.getCol(), tile.getRow()))
        return WalkResult::advance();
      std::optional<AIE::PacketInfoAttr> packet = memcpyPacket(op, allocation);
      if (packet &&
          failed(verifyChannelPacketTypeDirection(
              op, tile.getCol(), tile.getRow(), allocation.getChannelIndex(),
              allocation.getChannelDir(), packet->getPktType())))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
  }

  // The MM2S channel whose control register is at `addr` on tile (col, row),
  // and that register's Packet_Type field.
  std::optional<std::pair<int, const AIE::BitFieldInfo *>>
  ctrlRegister(int col, int row, uint32_t addr) {
    if (!hasChannelPacketType(tm, col, row))
      return std::nullopt;
    auto [it, inserted] = ctrlRegs.try_emplace({col, row});
    if (inserted) {
      for (int ch = 0; ch < 16; ++ch) {
        const AIE::RegisterInfo *reg = tm.lookupRegister(
            "DMA_MM2S_" + std::to_string(ch) + "_Ctrl", {col, row},
            /*isMem=*/true);
        if (!reg)
          break;
        if (const AIE::BitFieldInfo *field = reg->getField("Packet_Type"))
          it->second[tm.getLocalDmaControlAddress(
              col, row, ch, AIE::DMAChannelDir::MM2S)] = {ch, field};
      }
    }
    auto found = it->second.find(addr);
    if (found == it->second.end())
      return std::nullopt;
    return found->second;
  }

  // A raw write of a channel control register: the type it sets, if known.
  Effect classifyCtrlWrite(Value address, Value value, Value mask,
                           std::optional<uint32_t> col,
                           std::optional<uint32_t> row) {
    std::optional<uint32_t> addr = getConstantIntOperand(address);
    if (!addr || !col || !row)
      return {};
    auto reg = ctrlRegister(*col, *row, *addr);
    if (!reg)
      return {};
    std::optional<uint32_t> fieldMask = tm.getFieldMask(*reg->second);
    if (!fieldMask)
      return {};
    std::optional<uint32_t> maskVal =
        mask ? getConstantIntOperand(mask) : std::optional<uint32_t>(~0u);
    if (maskVal && (*maskVal & *fieldMask) == 0)
      return {};
    Effect e;
    e.kind = Effect::Kind::CtrlWrite;
    e.key = {static_cast<int>(*col), static_cast<int>(*row), reg->first};
    std::optional<uint32_t> val = getConstantIntOperand(value);
    if (!val || !maskVal || (*maskVal & *fieldMask) != *fieldMask)
      return e;
    uint32_t limit = *fieldMask >> llvm::countr_zero(*fieldMask);
    for (uint32_t t = 0; t <= limit; ++t) {
      if (tm.encodeFieldValue(*reg->second, t) == (*val & *fieldMask)) {
        e.type = t;
        break;
      }
    }
    return e;
  }

  Effect classify(Operation *op) {
    Effect e;
    if (auto start = dyn_cast<DMAStartTaskOp>(op)) {
      if (owner != ChannelPacketTypeOwner::Tasks)
        return {};
      DMAConfigureTaskOp cfg = start.getTaskOp();
      if (!cfg && !start.getTask().getDefiningOp<DMAConfigureTaskForOp>())
        cfg = getUniqueReachableConfigure(start.getTask());
      std::optional<Key> key = keyOf(cfg);
      if (!key)
        return {};
      e.kind = Effect::Kind::Push;
      e.key = *key;
      e.issuesToken = start.getPushIssueToken(cfg);
      if (auto it = taskTypes.find(cfg); it != taskTypes.end()) {
        e.stamped = true;
        e.type = it->second;
      }
      e.owned = true;
      return e;
    }
    if (auto await = dyn_cast<DMAAwaitTaskOp>(op)) {
      if (owner != ChannelPacketTypeOwner::Tasks)
        return {};
      DMAConfigureTaskOp cfg = await.getTaskOp();
      if (!cfg) {
        SmallVector<DMAConfigureTaskOp> configures;
        (void)getReachableConfigures(await.getTask(), configures);
        cfg = configures.empty() ? nullptr : configures.front();
      }
      std::optional<Key> key = keyOf(cfg);
      if (!key)
        return {};
      e.kind = Effect::Kind::Await;
      e.key = *key;
      return e;
    }
    if (auto copy = dyn_cast<NpuDmaMemcpyNdOp>(op)) {
      AIE::ShimDMAAllocationOp allocation = allocationOf(copy.getMetadata());
      if (!allocation)
        return {};
      AIE::TileOp tile = allocation.getTileOp();
      std::optional<Key> key =
          keyOf(tile.getCol(), tile.getRow(), allocation.getChannelDir(),
                allocation.getChannelIndex());
      if (!key)
        return {};
      e.kind = Effect::Kind::Push;
      e.key = *key;
      e.issuesToken = copy.getIssueToken();
      if (std::optional<AIE::PacketInfoAttr> packet =
              memcpyPacket(copy, allocation)) {
        e.stamped = true;
        e.type = packet->getPktType();
      }
      e.owned = owner == ChannelPacketTypeOwner::Memcpys;
      return e;
    }
    if (auto push = dyn_cast<NpuPushQueueOp>(op)) {
      std::optional<Key> key = keyOf(push.getColumn(), push.getRow(),
                                     push.getDirection(), push.getChannel());
      if (!key)
        return {};
      e.kind = Effect::Kind::Push;
      e.key = *key;
      e.issuesToken = push.getIssueToken();
      e.stamped = true;
      e.channelType = true;
      return e;
    }
    if (auto write = dyn_cast<NpuMaskWrite32Op>(op))
      return write.getBuffer()
                 ? Effect{}
                 : classifyCtrlWrite(write.getAddress(), write.getValue(),
                                     write.getMask(), write.getColumn(),
                                     write.getRow());
    if (auto write = dyn_cast<NpuWrite32Op>(op))
      return write.getBuffer()
                 ? Effect{}
                 : classifyCtrlWrite(write.getAddress(), write.getValue(),
                                     Value(), write.getColumn(),
                                     write.getRow());
    std::optional<Key> awaited;
    if (auto sync = dyn_cast<NpuSyncOp>(op)) {
      if (std::optional<DmaQueueModel::ChannelKey> k = syncChannelKey(sync))
        awaited = keyOf((*k)[0], (*k)[1],
                        static_cast<AIE::DMAChannelDir>((*k)[2]), (*k)[3]);
    } else if (auto wait = dyn_cast<NpuDmaWaitOp>(op)) {
      if (AIE::ShimDMAAllocationOp allocation =
              allocationOf(wait.getSymbolAttr()))
        awaited = keyOf(
            allocation.getTileOp().getCol(), allocation.getTileOp().getRow(),
            allocation.getChannelDir(), allocation.getChannelIndex());
    }
    if (!awaited)
      return {};
    e.kind = Effect::Kind::Await;
    e.key = *awaited;
    return e;
  }

  LogicalResult apply(Operation *op, const Effect &e, State &st, bool emit) {
    Channel &ch = st[e.key];
    switch (e.kind) {
    case Effect::Kind::None:
      return success();
    case Effect::Kind::CtrlWrite:
      ch.type = e.type;
      return success();
    case Effect::Kind::Await: {
      // The await takes the oldest token, as in DmaQueueModel::awaitToken.
      auto *tok = llvm::find_if(
          ch.inFlight, [](const InFlight &f) { return f.issuesToken; });
      if (tok == ch.inFlight.end())
        return success();
      // A repeated push may have instances behind the one that completed.
      ch.inFlight.erase(ch.inFlight.begin(),
                        tok->repeated ? tok : std::next(tok));
      return success();
    }
    case Effect::Kind::Push:
      break;
    }
    std::optional<uint32_t> type = e.channelType ? ch.type : e.type;
    std::optional<uint32_t> newType =
        e.stamped && !e.channelType ? e.type : std::nullopt;
    if (newType && ch.type != newType) {
      uint32_t t = *newType;
      auto *running = llvm::find_if(ch.inFlight, [&](const InFlight &f) {
        return f.stamped && f.type != t;
      });
      if (running != ch.inFlight.end() && emit) {
        auto diag = op->emitOpError("sets the packet type of tile (")
                    << e.key[0] << ", " << e.key[1] << ") MM2S channel "
                    << e.key[2] << " to " << t
                    << " while an earlier transfer on that channel ";
        if (running->type)
          diag << "with packet type " << *running->type;
        else
          diag << "of unknown packet type";
        diag << " may not have finished; a transfer takes its packet header "
                "from the channel's packet type when it starts. Await the "
                "earlier transfer first";
        diag.attachNote(running->op->getLoc()) << "earlier transfer here";
        return failure();
      }
      if (e.owned && emit) {
        OpBuilder builder(op);
        if (failed(emitChannelPacketType(builder, op, tm, e.key[0], e.key[1],
                                         e.key[2], AIE::DMAChannelDir::MM2S,
                                         t)))
          return failure();
      }
      ch.type = t;
    }
    ch.inFlight.push_back({op, nextId++, e.issuesToken, e.stamped, type});
    return success();
  }

  bool isRelevant(Operation *regionOp) {
    return regionOp
        ->walk([&](Operation *op) {
          if (isa<DMAConfigureTaskOp, DMAConfigureTaskForOp>(op))
            return WalkResult::skip();
          return classify(op).kind == Effect::Kind::None
                     ? WalkResult::advance()
                     : WalkResult::interrupt();
        })
        .wasInterrupted();
  }

  // Add src's in-flight pushes to dst, once per push.
  static void merge(State &dst, const State &src) {
    for (const auto &[key, ch] : src) {
      SmallVector<InFlight, 4> &into = dst[key].inFlight;
      for (const InFlight &f : ch.inFlight) {
        auto *it = llvm::find_if(
            into, [&](const InFlight &g) { return g.id == f.id; });
        if (it == into.end())
          into.push_back(f);
        else
          it->repeated |= f.repeated;
      }
    }
  }

  static void forgetTypes(State &st) {
    for (auto &entry : st)
      entry.second.type.reset();
  }

  // A region is visited from what may be in flight on entry, plus for a loop
  // body what an earlier iteration may leave. Its awaits are not credited after
  // it, since it may not run, and the types it leaves are unknown.
  LogicalResult visitRegionOp(Operation *op, State &st, bool emit) {
    if (!isRelevant(op))
      return success();
    State entry = st;
    forgetTypes(entry);
    State exit = entry;
    auto branch = dyn_cast<RegionBranchOpInterface>(op);
    for (auto [index, region] : llvm::enumerate(op->getRegions())) {
      bool repetitive = !branch || branch.isRepetitiveRegion(index);
      for (Block &block : region) {
        State seed = entry;
        if (repetitive) {
          State once = entry;
          (void)visitBlock(block, once, /*emit=*/false);
          merge(seed, once);
        }
        State s = seed;
        if (failed(visitBlock(block, s, emit)))
          return failure();
        if (repetitive)
          for (auto &channel : s)
            for (InFlight &f : channel.second.inFlight)
              f.repeated |= region.isAncestor(f.op->getParentRegion());
        merge(exit, s);
      }
    }
    forgetTypes(exit);
    st = std::move(exit);
    return success();
  }

  LogicalResult visitBlock(Block &block, State &st, bool emit) {
    for (Operation &op : block) {
      if (isa<DMAConfigureTaskOp, DMAConfigureTaskForOp>(op))
        continue;
      if (op.getNumRegions()) {
        if (failed(visitRegionOp(&op, st, emit)))
          return failure();
        continue;
      }
      Effect e = classify(&op);
      if (e.kind != Effect::Kind::None && failed(apply(&op, e, st, emit)))
        return failure();
    }
    return success();
  }

  Operation *device;
  const AIE::AIETargetModel &tm;
  ChannelPacketTypeOwner owner;
  SymbolTable symbols;
  // The packet type of each packet-enabled task on a channel-typed tile.
  llvm::DenseMap<Operation *, uint32_t> taskTypes;
  std::map<std::pair<int, int>,
           llvm::DenseMap<uint32_t, std::pair<int, const AIE::BitFieldInfo *>>>
      ctrlRegs;
  unsigned nextId = 1;
};

} // namespace

LogicalResult placeChannelPacketTypeWrites(Operation *device,
                                           ChannelPacketTypeOwner owner) {
  return ChannelPacketTypePlacer(device, owner).run();
}

namespace {

// Arrays are innermost-first: [d0, d1, d2, d3, iter]. Every value is i32,
// ready to pack into its BD field.
struct EncodedBd {
  Value hwS[5], hwT[5];  // granule-scaled wraps and biased steps
  Value d2Wrap;          // D2_Wrap, set only for a BD with a d3
  Value bufLen;          // buffer_length, in address-gen granules
  Value iterSizeField;   // iteration_size, zeroed for a pure repeat
  Value repeatCount;     // outer-dim repeat for the caller's queue push
  bool isLinear = false; // d0..d3 folded into buffer_length
};

LogicalResult
encodeBdCommon(OpBuilder &builder, Location loc, const AIE::AIETargetModel &tm,
               const AIE::DmaBdLayout &layout, int tileCol, int tileRow,
               AIE::DMAChannelDir direction, ArrayRef<OpFoldResult> mixedSizes,
               ArrayRef<OpFoldResult> mixedStrides, uint64_t elemWidth,
               OpFoldResult lenElems, EncodedBd &out) {
  auto i32ty = builder.getIntegerType(32);
  uint32_t gran = tm.getAddressGenGranularity();
  SmallVector<OpFoldResult, 5> sizesRev(llvm::reverse(mixedSizes));
  SmallVector<OpFoldResult, 5> stridesRev(llvm::reverse(mixedStrides));
  auto cst = [&](OpFoldResult v) { return getConstantIntValue(v); };
  auto constEq = [&](OpFoldResult v, int64_t c) {
    auto k = cst(v);
    return k && *k == c;
  };
  // Five entries are [iteration, d3, d2, d1, d0]. A d3 of size 1 is dropped,
  // as on the static path, stride and all; four entries get a d3 of size 1 in
  // its slot.
  if (sizesRev.size() == 5 && constEq(sizesRev[3], 1))
    stridesRev[3] = builder.getI64IntegerAttr(0);
  bool useD3 = sizesRev.size() == 5 && !constEq(sizesRev[3], 1);
  if (sizesRev.size() == 4) {
    sizesRev.insert(sizesRev.begin() + 3, builder.getI64IntegerAttr(1));
    stridesRev.insert(stridesRev.begin() + 3, builder.getI64IntegerAttr(0));
  }
  // A transfer with no data layout transformation at all (mirrors
  // AIEX::isLinearTransfer). Canonicalization zeroes size-1 strides before this
  // runs, hence the stride == 0 tests.
  auto knownLinear = [&]() {
    return !useD3 && constEq(sizesRev[1], 1) && constEq(sizesRev[2], 1) &&
           constEq(stridesRev[0], 1) && constEq(stridesRev[1], 0) &&
           constEq(stridesRev[2], 0);
  };
  // Folding d0..d3 into buffer_length dodges the d0 wrap, but only a shim NOC
  // tile's length field is wide enough to absorb a merely-contiguous scan; the
  // static path draws the line in the same place, in AIEDMATasksToNPU.cpp's
  // treatAsLinear. The fold is still bounded by the layout's buffer_length.
  out.isLinear =
      knownLinear() || (tm.isShimNOCTile(tileCol, tileRow) &&
                        isKnownContiguousPattern(sizesRev, stridesRev));
  bool isLinear = out.isLinear;
  // A ControlMM2S or TraceS2MM BD has no addressing dimensions.
  if (!layout.d0Size.exists() && !isLinear)
    return emitError(loc)
           << AIE::stringifyDMAChannelDir(direction)
           << " buffer descriptors have no addressing dimensions: a "
              "runtime-valued transfer must be known to be contiguous";
  // Only a d3 that is neither dropped nor folded into the length needs the
  // layout's d3 fields.
  if (useD3 && !isLinear && !layout.d3Stride.exists())
    return emitError(loc) << AIE::stringifyDMAChannelDir(direction)
                          << " buffer descriptors of tile (" << tileCol << ", "
                          << tileRow
                          << ") have no d3, which this access pattern needs";

  Value inS[5], inT[5];
  for (int i = 0; i < 5; i++) {
    inS[i] = getAsI64(builder, loc, sizesRev[i]);
    inT[i] = getAsI64(builder, loc, stridesRev[i]);
    if (!inS[i] || !inT[i])
      return failure();
  }

  // Host-side guards: every size and stride must land in its BD field, checked
  // in the element domain before any scaling can wrap. Over constant operands
  // they fold away (the verifiers already checked those) or fail here.
  uint64_t ew = elemWidth;
  uint64_t wrapMax = (1ULL << tm.getDmaBdWrapBits(tileCol, tileRow)) - 1;
  uint64_t d2WrapMax = layout.d2Size.exists() ? layout.d2Size.mask() : wrapMax;
  uint64_t maxLen = layout.bufferLength.mask();
  uint64_t maxStride =
      ((1ULL << tm.getDmaBdStepBits(tileCol, tileRow)) - 1 + layout.stepBias) *
      gran / ew;
  uint64_t maxIterations = 1ULL << tm.getDmaBdIterBits(tileCol, tileRow);
  uint64_t maxRepeats = tm.getMaxRepeatCount() + 1;
  GuardBuilder g{builder, loc};
  uint64_t sizeMax[5];
  auto checkSize = [&](int i, uint64_t hi) {
    sizeMax[i] = getConstantIntValue(sizesRev[i]).value_or(hi);
    return g.check(g.inRange1(inS[i], hi),
                   (i == 4 ? Twine("a runtime DMA repeat count")
                           : "a runtime DMA d" + Twine(i) + " size") +
                       " must be in [1:" + Twine(hi) + "]");
  };
  // d2 wraps (D2_Wrap) only when the BD steps a d3 of size > 1; otherwise
  // buffer_length bounds it. A runtime d3 may be 1, so its bound is checked on
  // the host, conditional on the d3 size.
  bool d2WrapsConst = useD3 && !isLinear && cst(sizesRev[3]);
  bool d2WrapsRuntime = useD3 && !isLinear && !d2WrapsConst;
  if (failed(checkSize(0, (isLinear ? maxLen : wrapMax) * gran / ew)) ||
      failed(checkSize(1, isLinear ? maxLen : wrapMax)) ||
      failed(checkSize(2, d2WrapsConst ? d2WrapMax : maxLen)) ||
      failed(checkSize(3, maxLen)) || failed(checkSize(4, maxRepeats)))
    return failure();
  if (d2WrapsRuntime &&
      failed(g.check(g.either(g.ule(inS[3], 1), g.ule(inS[2], d2WrapMax)),
                     "a runtime DMA d2 size must be in [1:" + Twine(d2WrapMax) +
                         "] when the d3 size is > 1")))
    return failure();
  Value pureRepeat = g.eq(inT[4], 0);
  if (failed(g.check(
          g.either(pureRepeat, g.ule(g.sub(inS[4], 1), maxIterations - 1)),
          "a runtime DMA iteration count must be in [1:" +
              Twine(maxIterations) + "]")))
    return failure();
  bool hasD0Stride = layout.d0Stride.exists();
  for (int i = 0; i < 5; i++) {
    if (i < 4 && (isLinear || (i == 0 && (ew > gran || !hasD0Stride))))
      continue;
    Value inRange =
        i == 4 ? g.ule(inT[4], maxStride) : g.inRange1(inT[i], maxStride);
    if (failed(g.check(g.either(g.ule(inS[i], 1), inRange),
                       (i == 4 ? Twine("a runtime DMA iteration stride")
                               : "a runtime DMA d" + Twine(i) + " stride") +
                           " must be in [" + Twine(i == 4 ? 0 : 1) + ":" +
                           Twine(maxStride) + "] when its size > 1")))
      return failure();
  }

  // A non-word element's innermost stride must be 1 (see verifyStridesWraps),
  // and so must any stride on a BD without a d0 step field.
  if (!hasD0Stride) {
    Value d0Unit = g.eq(inT[0], 1);
    if (failed(g.check(g.either(g.ule(inS[0], 1), d0Unit),
                       "a runtime DMA d0 stride must be 1: this tile's BDs "
                       "have no d0 stride")))
      return failure();
  } else if (ew != gran) {
    Value d0Unit = g.eq(inT[0], 1);
    if (failed(g.check(g.either(g.ule(inS[0], 1), d0Unit),
                       "a runtime DMA d0 stride must be 1 for " +
                           Twine(ew / 8) +
                           "-byte elements (the DMA moves whole " +
                           Twine(gran / 8) + "-byte granules)")))
      return failure();
  }

  // A size or stride whose byte extent is not a whole number of granules is
  // unrealizable (mirrors verifyStridesWraps).
  int64_t divisor = bdGranuleDivisor(elemWidth, gran);
  if (divisor > 1) {
    auto checkMultiple = [&](Value v, const Twine &what) {
      return g.check(g.multipleOf(v, divisor),
                     "a runtime DMA " + what + " must be a multiple of " +
                         Twine(divisor) + " elements (whole " +
                         Twine(gran / 8) + "-byte granules)");
    };
    if (failed(checkMultiple(inS[0], "d0 size")))
      return failure();
    for (int i = 1; i < 5; i++)
      if (failed(checkMultiple(inT[i], i == 4 ? Twine("iteration stride")
                                              : "d" + Twine(i) + " stride")))
        return failure();
  }

  // Compute the hardware sizes/strides via the shared encoder.
  Value hwS[5], hwT[5];
  SsaStridePolicy policy(builder, loc);
  encodeHardwareStridesWraps(policy, elemWidth, gran, layout.stepBias, inS, inT,
                             hwS, hwT);

  // buffer_length is the d0*d1*d2*d3 extent in granules (a d3 of size 1 adds
  // nothing). Every size is already bounded by 2^32, and each partial product
  // only counts once the previous one is in range, so none can wrap. The guard
  // is skipped when the size bounds alone keep it in range. A dma_task's
  // explicit `len` must agree with it.
  SmallVector<Value, 3> partial = {g.mul(hwS[0], inS[1])};
  for (int i = 2; i < 4; i++)
    if (Value next = g.mul(partial.back(), inS[i]); next != partial.back())
      partial.push_back(next);
  Value bufLen = partial.back();
  uint64_t lenMax = sizeMax[0] * ew / gran;
  for (int i = 1; i < 4; i++)
    lenMax = llvm::SaturatingMultiply(lenMax, sizeMax[i]);
  if (lenMax > maxLen) {
    Value lenFits = g.ule(bufLen, maxLen);
    for (Value p : llvm::drop_begin(llvm::reverse(partial)))
      lenFits = g.both(g.ule(p, maxLen), lenFits);
    if (failed(g.check(lenFits, "a runtime DMA transfer exceeds the " +
                                    Twine(maxLen) +
                                    "-granule BD buffer_length")))
      return failure();
  }
  if (lenElems) {
    Value lenV = getAsI64(builder, loc, lenElems);
    if (!lenV)
      return failure();
    if (failed(g.check(g.inRange1(lenV, maxLen * gran / ew),
                       "a runtime DMA length must be in [1:" +
                           Twine(maxLen * gran / ew) + "] elements")) ||
        (divisor > 1 &&
         failed(g.check(g.multipleOf(lenV, divisor),
                        "a runtime DMA length must be a multiple of " +
                            Twine(divisor) + " elements (whole " +
                            Twine(gran / 8) + "-byte granules)"))))
      return failure();
    // Elements to granules; the multiple-of check above makes it exact. An
    // element width that neither divides nor is a multiple of the granule
    // (e.g. i24) scales by the full ratio.
    Value lenGranules;
    if (ew % gran == 0)
      lenGranules = g.mul(lenV, g.cst(ew / gran));
    else if (gran % ew == 0)
      lenGranules =
          builder.createOrFold<arith::DivUIOp>(loc, lenV, g.cst(gran / ew));
    else
      lenGranules = builder.createOrFold<arith::DivUIOp>(
          loc, g.mul(lenV, g.cst(ew)), g.cst(gran));
    if (failed(g.check(g.eq(lenGranules, bufLen),
                       Twine("a runtime DMA length must equal the ") +
                           (useD3 ? "d0*d1*d2*d3" : "d0*d1*d2") +
                           " extent of its dimensions")))
      return failure();
  }

  auto asI32 = [&](Value v) {
    return builder.createOrFold<arith::TruncIOp>(loc, i32ty, v);
  };
  for (int i = 0; i < 5; i++) {
    out.hwS[i] = asI32(hwS[i]);
    out.hwT[i] = asI32(hwT[i]);
  }
  out.bufLen = asI32(bufLen);
  // D2_Wrap is written only for a BD with a d3, and a runtime d3 of size 1
  // leaves it 0 like the static path, which drops such a d3.
  if (useD3)
    out.d2Wrap = asI32(policy.selectGT1(inS[3], hwS[2], policy.cst(0)));

  // iteration_size: a zero outer stride is a pure repeat (carried by
  // repeat_count), so the field must be 0 like AIEDmaToNpu; gate it on the
  // stride while leaving hwS[4] for repeatCount. hwT[4] already collapses to 0.
  out.iterSizeField = asI32(policy.selectGT0(inT[4], hwS[4], policy.cst(0)));

  // repeat_count for the queue push is the biased outer size (N > 1 ? N - 1 :
  // 0), matching the static path. A constant folds so the static push_queue
  // lowering can consume it; a runtime size yields the SSA hwS[4].
  if (auto outerConst = getConstantIntValue(sizesRev[4])) {
    int64_t r = *outerConst > 1 ? *outerConst - 1 : 0;
    out.repeatCount =
        arith::ConstantOp::create(builder, loc, IntegerAttr::get(i32ty, r));
  } else {
    out.repeatCount = out.hwS[4];
  }
  return success();
}

// A ControlMM2S or TraceS2MM layout lacks the lock fields, and TraceS2MM the
// packet ones: a template field set there has nowhere to go, and a constant one
// must fit its narrower field (as for NpuWriteBdOp's verifier, with its
// messages).
LogicalResult verifyTemplateFields(Location loc, const AIE::DmaBdLayout &layout,
                                   AIE::DMAChannelDir direction,
                                   const BdTemplateFields &f) {
  struct {
    StringRef name;
    const AIE::DmaBdField &field;
    int64_t value;
    bool runtime;
  } fields[] = {
      {"enable_packet", layout.enablePacket, f.enable_packet, false},
      {"packet_id", layout.packetId, f.packet_id, false},
      {"packet_type", layout.packetType, f.packet_type, false},
      {"out_of_order_id", layout.outOfOrderId, f.out_of_order_id, false},
      {"iteration_current", layout.iterationCurrent, f.iteration_current,
       false},
      {"next_bd", layout.nextBd, f.next_bd_id, bool(f.next_bd_id_val)},
      {"use_next_bd", layout.useNextBd, f.use_next_bd, false},
      {"lock_rel_val", layout.lockRelValue, f.lock_rel_val,
       bool(f.lock_rel_val_val)},
      {"lock_rel_id", layout.lockRelId, f.lock_rel_id, false},
      {"lock_acq_enable", layout.lockAcqEnable, f.lock_acq_enable, false},
      {"lock_acq_val", layout.lockAcqValue, f.lock_acq_val,
       bool(f.lock_acq_val_val)},
      {"lock_acq_id", layout.lockAcqId, f.lock_acq_id, false},
  };
  for (const auto &field : fields) {
    if (field.value == 0 && !field.runtime)
      continue;
    if (!field.field.exists())
      return emitError(loc)
             << AIE::stringifyDMAChannelDir(direction)
             << " buffer descriptors have no " << field.name << " field";
    if (!field.runtime &&
        (field.value < 0 ||
         static_cast<uint64_t>(field.value) > field.field.mask()))
      return emitError(loc)
             << field.name << " exceeds the [0:" << field.field.mask()
             << "] range of " << AIE::stringifyDMAChannelDir(direction)
             << " buffer descriptors";
  }
  return success();
}

// dynamic-matches-static-words.mlir holds this to WriteBdToBlockWritePattern.
void packBdWords(OpBuilder &builder, Location loc,
                 const AIE::AIETargetModel &tm, const AIE::DmaBdLayout &layout,
                 const BdTemplateFields &f, const EncodedBd &e,
                 uint32_t burstLength, uint32_t axcache,
                 SmallVectorImpl<Value> &wordsOut) {
  using Field = std::tuple<Value, uint32_t, uint32_t>;
  SmallVector<uint32_t, 8> constWords(layout.numWords, 0);
  SmallVector<SmallVector<Field, 3>, 8> runtimeWords(layout.numWords);
  auto set = [&](const AIE::DmaBdField &field, uint64_t value) {
    if (field.exists())
      constWords[field.word] |= field.place(value);
  };
  auto add = [&](const AIE::DmaBdField &field, Value value) {
    if (field.exists())
      runtimeWords[field.word].push_back({value, field.mask(), field.shift});
  };

  set(layout.enablePacket, f.enable_packet);
  set(layout.packetType, f.packet_type);
  set(layout.packetId, f.packet_id);
  set(layout.outOfOrderId, f.out_of_order_id);
  set(layout.iterationCurrent, f.iteration_current);
  if (layout.burstLength.exists())
    set(layout.burstLength, AIE::getShimBurstLengthEncoding(tm, burstLength));
  set(layout.axcache, axcache);
  if (f.next_bd_id_val)
    add(layout.nextBd, f.next_bd_id_val);
  else
    set(layout.nextBd, f.next_bd_id);
  set(layout.useNextBd, f.use_next_bd);
  set(layout.validBd, 1);
  if (f.lock_rel_val_val)
    add(layout.lockRelValue, f.lock_rel_val_val);
  else
    set(layout.lockRelValue, f.lock_rel_val);
  set(layout.lockRelId, f.lock_rel_id);
  set(layout.lockAcqEnable, f.lock_acq_enable);
  if (f.lock_acq_val_val)
    add(layout.lockAcqValue, f.lock_acq_val_val);
  else
    set(layout.lockAcqValue, f.lock_acq_val);
  set(layout.lockAcqId, f.lock_acq_id);

  add(layout.bufferLength, e.bufLen);
  if (!e.isLinear) {
    add(layout.d0Size, e.hwS[0]);
    add(layout.d0Stride, e.hwT[0]);
    add(layout.d1Size, e.hwS[1]);
    add(layout.d1Stride, e.hwT[1]);
    add(layout.d2Stride, e.hwT[2]);
    // As in WriteBdToBlockWritePattern, only a BD with a d3 wraps d2.
    if (e.d2Wrap) {
      add(layout.d2Size, e.d2Wrap);
      add(layout.d3Stride, e.hwT[3]);
    }
  }
  add(layout.iterationSize, e.iterSizeField);
  add(layout.iterationStride, e.hwT[4]);

  wordsOut.clear();
  for (auto [constWord, fields] : llvm::zip(constWords, runtimeWords)) {
    if (fields.empty()) {
      wordsOut.push_back(createConstantI32(builder, loc, constWord));
      continue;
    }
    auto [value, mask, shift] = fields.front();
    if (constWord == 0 && fields.size() == 1 && mask == 0xFFFFFFFF &&
        shift == 0) {
      wordsOut.push_back(value);
      continue;
    }
    Value word = buildBdWord(builder, loc, fields);
    if (constWord != 0)
      word = builder.createOrFold<arith::OrIOp>(
          loc, createConstantI32(builder, loc, constWord), word);
    wordsOut.push_back(word);
  }
}

} // namespace

LogicalResult
buildBdWords(OpBuilder &builder, Location loc,
             const AIE::AIETargetModel &targetModel, int tileCol, int tileRow,
             const BdTemplateFields &f, ArrayRef<OpFoldResult> mixedSizes,
             ArrayRef<OpFoldResult> mixedStrides, uint64_t elemWidth,
             uint32_t burstLength, uint32_t axcache, OpFoldResult lenElems,
             Value &repeatCountOut, SmallVectorImpl<Value> &wordsOut,
             AIE::DMAChannelDir direction) {
  const AIE::DmaBdLayout *layout =
      targetModel.getDmaBdLayout(tileCol, tileRow, direction);
  if (!layout)
    return emitError(loc, "no ") << AIE::stringifyDMAChannelDir(direction)
                                 << " buffer descriptor layout on tile ("
                                 << tileCol << ", " << tileRow << ")";
  if (AIE::getDMAChannelBundle(direction) != AIE::WireBundle::DMA &&
      failed(verifyTemplateFields(loc, *layout, direction, f)))
    return failure();
  EncodedBd e;
  if (failed(encodeBdCommon(builder, loc, targetModel, *layout, tileCol,
                            tileRow, direction, mixedSizes, mixedStrides,
                            elemWidth, lenElems, e)))
    return failure();
  repeatCountOut = e.repeatCount;

  packBdWords(builder, loc, targetModel, *layout, f, e, burstLength, axcache,
              wordsOut);
  return success();
}

} // namespace xilinx::AIEX
