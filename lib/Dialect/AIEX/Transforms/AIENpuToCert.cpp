//===- AIENpuToCert.cpp ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Conversion/AIEToConfiguration/AIEToConfiguration.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"

#include <bitset>
#include <map>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIENPUTOCERT
#define GEN_PASS_DEF_AIECERTPAGES
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

using namespace mlir;
using namespace xilinx;

#define DEBUG_TYPE "npu-to-cert"

namespace {

// Trigger splitting below the 8 KB page limit to allow for estimated padding.
// An unsplittable page is an error only if it exceeds cert_page_limit.
static constexpr uint32_t cert_page_size = 8000;
static constexpr uint32_t cert_page_limit = 8192;

// Per-job control-code overhead: START_JOB (ISA_OPSIZE_START_JOB = 0x08) plus
// END_JOB (ISA_OPSIZE_END_JOB = 0x04), emitted around every job's body by
// emitJob.
static constexpr uint32_t cert_job_start_cost = 8;
static constexpr uint32_t cert_job_end_cost = 4;

// True if `seq` holds its device's generated configuration, i.e. carries the
// aie.generated_configure tag, either from convert-aie-to-transaction or from
// tagConfigureByName.
static bool isGeneratedConfigure(AIE::RuntimeSequenceOp seq) {
  return AIE::AIEDialect::GeneratedConfigureAttrHelper(seq.getContext())
      .isAttrPresent(seq);
}

// Hand-written IR may have no tag: there the sequence named `configure` is the
// configuration. Tag it, unless a sequence of the device is already tagged (the
// generated one was then named `configure0`, and `configure` is the user's).
// Runs on every device before any sequence is converted, so the choice does
// not depend on conversion order.
static void tagConfigureByName(AIE::DeviceOp device) {
  auto seqs = device.getBody()->getOps<AIE::RuntimeSequenceOp>();
  if (llvm::any_of(seqs, isGeneratedConfigure))
    return;
  for (auto seq : seqs)
    if (seq.getSymName() == "configure") {
      AIE::AIEDialect::GeneratedConfigureAttrHelper(device.getContext())
          .setAttr(seq, UnitAttr::get(device.getContext()));
      return;
    }
}

// The generated configuration sequence of `device`, or null if it has none.
static AIE::RuntimeSequenceOp findGeneratedConfigure(AIE::DeviceOp device) {
  for (auto seq : device.getBody()->getOps<AIE::RuntimeSequenceOp>())
    if (isGeneratedConfigure(seq))
      return seq;
  return nullptr;
}

// On AIE4 loading a PDI does not reset the array, so generated configuration
// (even an empty one) starts with a partition reset; hand-written code and pure
// dispatchers are left alone.
static LogicalResult prependPartitionReset(AIE::DeviceOp device) {
  if (!isa<AIE::AIE4TargetModel>(device.getTargetModel()) ||
      AIE::isPureDispatcher(device))
    return success();
  AIE::RuntimeSequenceOp seq = findGeneratedConfigure(device);
  if (!seq)
    return success();
  if (seq.getBody().empty())
    seq.getBody().emplaceBlock();
  OpBuilder builder = OpBuilder::atBlockBegin(&seq.getBody().front());
  AIEX::BlockwriteData payloads(device, "reset_");
  return AIE::generateAndInsertPartitionResetOps(
      builder, device, payloads, AIE::AIEToConfigurationOutputType::Transaction,
      /*incoming=*/device);
}

// Marks an aiex.npu.blockwrite whose enqueue is `new_chain` (see
// cert.uc_dma_write_des_sync). Private to this file.
static constexpr llvm::StringLiteral kChainStart =
    "aie_npu_to_cert.chain_start";

// Rewrites the configuration writes of an AIE4 device as block writes, which
// NpuBlockWriteToCertUcDma lowers to uC-DMA chains. See
// docs/AIE4ConfigurationDelivery.md.
class ConfigUcDmaWriter {
public:
  explicit ConfigUcDmaWriter(AIE::DeviceOp device)
      : device(device), targetModel(device.getTargetModel()),
        payloads(device, "config_") {
    for (auto global : device.getBody()->getOps<memref::GlobalOp>())
      globals[global.getSymNameAttr()] = global;
  }

  // Converts the writes of the ops in [begin, end). The register values known
  // there are those the writes from `windowBegin` on leave.
  void convert(Block::iterator windowBegin, Block::iterator begin,
               Block::iterator end);

private:
  struct Word {
    Operation *op;
    uint32_t address, value;
  };
  // Words written together by one block write.
  struct Run {
    SmallVector<Word> words;
    bool newChain = false;
  };
  enum class Starter { None, Queue, Core };

  AIE::DeviceOp device;
  const AIE::AIETargetModel &targetModel;
  AIEX::BlockwriteData payloads;
  llvm::DenseMap<StringAttr, memref::GlobalOp> globals;

  // The words `op` writes, or nullopt if they are not known.
  std::optional<SmallVector<uint32_t>> payloadWords(AIEX::NpuBlockWriteOp op);
  // Whether a mask write to the register at `address` may fold to a plain
  // write: only software writes it (core and DMA channel control).
  bool isPlainRegister(uint32_t address);
  // Whether writing `value` to `address` pushes a DMA queue entry or enables a
  // core.
  Starter starterAt(uint32_t address, uint32_t value);
  bool continues(const Word &prev, uint32_t address);
  void emit(const Run &run);
};

std::optional<SmallVector<uint32_t>>
ConfigUcDmaWriter::payloadWords(AIEX::NpuBlockWriteOp op) {
  auto get = op.getData().getDefiningOp<memref::GetGlobalOp>();
  if (!get)
    return std::nullopt;
  memref::GlobalOp global = globals.lookup(get.getNameAttr().getAttr());
  if (!global)
    return std::nullopt;
  auto initialValue = global.getInitialValue();
  if (!initialValue)
    return std::nullopt;
  auto data = dyn_cast<DenseIntElementsAttr>(*initialValue);
  if (!data || data.getElementType().getIntOrFloatBitWidth() != 32)
    return std::nullopt;
  SmallVector<uint32_t> words;
  for (const APInt &word : data.getValues<APInt>())
    words.push_back(word.getZExtValue());
  return words;
}

bool ConfigUcDmaWriter::isPlainRegister(uint32_t address) {
  // The register database does not record field access types, and a
  // read-write register such as a lock value can still be changed by a running
  // DMA or core, so the registers that fold are listed by name.
  const AIE::RegisterInfo *reg = targetModel.lookupRegisterByAddress(address);
  if (!reg)
    return false;
  StringRef name = reg->name;
  return name.equals_insensitive("Core_Control") ||
         (name.starts_with_insensitive("DMA_") &&
          name.ends_with_insensitive("_Ctrl"));
}

ConfigUcDmaWriter::Starter ConfigUcDmaWriter::starterAt(uint32_t address,
                                                        uint32_t value) {
  const AIE::RegisterInfo *reg = targetModel.lookupRegisterByAddress(address);
  if (!reg)
    return Starter::None;
  StringRef name = reg->name;
  if (name.ends_with_insensitive("_Start_Queue") ||
      name.ends_with_insensitive("_Task_Queue"))
    return Starter::Queue;
  if (name.equals_insensitive("Core_Control"))
    if (const AIE::BitFieldInfo *enable = reg->getField("Enable"))
      if (std::optional<uint32_t> mask = targetModel.getFieldMask(*enable))
        return value & *mask ? Starter::Core : Starter::None;
  return Starter::None;
}

bool ConfigUcDmaWriter::continues(const Word &prev, uint32_t address) {
  return address == prev.address + 4 &&
         targetModel.getTileFromAddress(address) ==
             targetModel.getTileFromAddress(prev.address);
}

void ConfigUcDmaWriter::convert(Block::iterator windowBegin,
                                Block::iterator begin, Block::iterator end) {
  // The value of each register word the writes so far fix.
  llvm::DenseMap<uint32_t, uint32_t> known;
  SmallVector<Run> runs;
  Run current;
  auto flush = [&] {
    if (!current.words.empty())
      runs.push_back(std::move(current));
    current = Run();
  };
  bool queueSeen = false, coreSeen = false;
  auto add = [&](Operation *op, uint32_t address, uint32_t value) {
    // The first queue push and the first core enable each get a chain of their
    // own, which starts a new one.
    Starter kind = starterAt(address, value);
    bool starter = kind == Starter::Queue  ? !std::exchange(queueSeen, true)
                   : kind == Starter::Core ? !std::exchange(coreSeen, true)
                                           : false;
    if (starter ||
        (!current.words.empty() && !continues(current.words.back(), address)))
      flush();
    current.words.push_back({op, address, value});
    if (starter) {
      current.newChain = true;
      flush();
    }
  };

  bool inRange = false;
  for (auto it = windowBegin; it != end; ++it) {
    inRange |= it == begin;
    Operation &op = *it;
    if (isa<arith::ConstantOp, memref::GetGlobalOp>(op))
      continue;
    if (isa<AIEX::NpuMaskPollOp, AIEX::NpuSyncOp>(op)) {
      flush();
      continue;
    }
    if (auto write = dyn_cast<AIEX::NpuWrite32Op>(op)) {
      std::optional<uint32_t> address;
      if (!write.getBuffer())
        address = write.getAbsoluteAddress();
      std::optional<uint32_t> value =
          AIEX::getConstantIntOperand(write.getValue());
      if (address && value) {
        known[*address] = *value;
        if (inRange) {
          add(&op, *address, *value);
          continue;
        }
      } else if (address) {
        known.erase(*address);
      } else {
        known.clear();
      }
      flush();
      continue;
    }
    if (auto write = dyn_cast<AIEX::NpuMaskWrite32Op>(op)) {
      std::optional<uint32_t> address;
      if (!write.getBuffer())
        address = write.getAbsoluteAddress();
      std::optional<uint32_t> value =
          AIEX::getConstantIntOperand(write.getValue());
      std::optional<uint32_t> mask =
          AIEX::getConstantIntOperand(write.getMask());
      bool folded = false;
      if (!address) {
        known.clear();
      } else if (!value || !mask) {
        known.erase(*address);
      } else if (auto word = known.find(*address); word != known.end()) {
        word->second = (word->second & ~*mask) | (*value & *mask);
        folded = inRange && isPlainRegister(*address);
        if (folded)
          add(&op, *address, word->second);
      }
      if (!folded)
        flush();
      continue;
    }
    flush();
    if (auto write = dyn_cast<AIEX::NpuBlockWriteOp>(op)) {
      std::optional<uint32_t> address;
      if (!write.getBuffer())
        address = write.getAbsoluteAddress();
      std::optional<SmallVector<uint32_t>> words = payloadWords(write);
      if (!address || !words) {
        known.clear();
        continue;
      }
      for (auto [i, word] : llvm::enumerate(*words))
        known[*address + 4 * i] = word;
      continue;
    }
    known.clear();
  }
  flush();
  for (const Run &run : runs)
    emit(run);
}

void ConfigUcDmaWriter::emit(const Run &run) {
  Operation *first = run.words.front().op;
  Location loc = first->getLoc();
  SmallVector<uint32_t> values;
  for (const Word &word : run.words)
    values.push_back(word.value);
  OpBuilder globalBuilder = OpBuilder::atBlockBegin(device.getBody());
  memref::GlobalOp global =
      payloads.getOrCreate(globalBuilder, device.getLoc(), values);
  globals[global.getSymNameAttr()] = global;
  OpBuilder builder(first);
  auto data = memref::GetGlobalOp::create(builder, loc, global.getType(),
                                          global.getName());
  auto write = AIEX::NpuBlockWriteOp::create(
      builder, loc, builder.getUI32IntegerAttr(run.words.front().address),
      data.getResult(), nullptr, nullptr, nullptr);
  if (run.newChain)
    write->setAttr(kChainStart, builder.getUnitAttr());
  for (const Word &word : run.words)
    word.op->erase();
}

// Returns the PDI id to use for a cert.load_pdi that references `deviceSymName`
// within `parentDevice`. If a load_pdi for that symbol already exists, its id
// is reused so repeated loads of the same PDI share an id; otherwise a fresh id
// (1-based, one past the current maximum) is assigned.
// These ids are provisional; aie-cert-assign-pdi-ids replaces them.
static uint32_t getOrAssignPdiId(AIE::DeviceOp parentDevice,
                                 StringRef deviceSymName) {
  uint32_t pdiId = 1;
  bool foundExisting = false;
  parentDevice.walk([&](AIEX::CertLoadPdiOp loadPdiOp) {
    if (loadPdiOp.getSymbol() == deviceSymName) {
      pdiId = loadPdiOp.getPdiId();
      foundExisting = true;
    } else if (!foundExisting) {
      pdiId = std::max(pdiId, loadPdiOp.getPdiId() + 1);
    }
  });
  return pdiId;
}

struct RuntimeSequenceToCertJob : OpConversionPattern<AIE::RuntimeSequenceOp> {
  using OpConversionPattern::OpConversionPattern;

  explicit RuntimeSequenceToCertJob(MLIRContext *context,
                                    PatternBenefit benefit = 1)
      : OpConversionPattern(context, benefit) {}

  LogicalResult
  matchAndRewrite(AIE::RuntimeSequenceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    bool isConfigure = isGeneratedConfigure(op);
    uint32_t newJobId = 1;
    if (!isConfigure) {
      uint32_t maxJobId = 1;
      op->getParentOp()->walk([&](AIEX::CertJobOp certJobOp) {
        maxJobId = std::max(maxJobId, certJobOp.getJobId());
      });
      newJobId = maxJobId + 1;
    }

    // Replace the runtime sequence with a job directly inside aie.device.
    // CertJobOp lists DeviceOp as an allowed parent in its ParentOneOf trait.
    // cert-legalize-pages later groups contiguous jobs into implicit pages.
    rewriter.setInsertionPoint(op);
    auto jobOp = AIEX::CertJobOp::create(rewriter, op.getLoc(), newJobId);

    // Tag the implicit configuration job so a later step can force it to be the
    // first page on uC0 and keep it out of user implicit pages.
    if (isConfigure)
      jobOp->setAttr("cert.configure", rewriter.getUnitAttr());

    // Clone runtime sequence body into job
    // Note: This preserves block arguments from the runtime sequence, which
    // will be present in the MLIR IR but are not emitted in the final assembly
    IRMapping remap;
    op.getRegion().cloneInto(&jobOp.getBody(), remap);
    AIEX::CertJobOp::ensureTerminator(jobOp.getBody(), rewriter, op->getLoc());

    // Erase the original runtime sequence
    rewriter.eraseOp(op);

    return success();
  }
};

// Tile coordinates replace the upper bits of a tile-relative address. Warn
// when the given address has upper bits of its own that disagree.
static void warnOnMismatchedTileBits(Operation *op, uint32_t address,
                                     uint32_t col, uint32_t row) {
  const auto &tm = AIE::getTargetModel(op);
  uint32_t expectedUpperBits = tm.getTileAddress(col, row);
  uint32_t upperBits = address & ~0xfffff;
  if (upperBits != 0 && upperBits != expectedUpperBits)
    op->emitWarning() << "address upper bits (0x" << llvm::utohexstr(upperBits)
                      << ") don't match row=" << row << " col=" << col
                      << " computed bits (0x"
                      << llvm::utohexstr(expectedUpperBits) << ")";
}

struct NpuWrite32ToCertWrite32 : OpConversionPattern<AIEX::NpuWrite32Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuWrite32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    std::optional<uint32_t> address =
        AIEX::getConstantIntOperand(op.getAddress());
    std::optional<uint32_t> value = AIEX::getConstantIntOperand(op.getValue());
    if (!address || !value)
      return op.emitOpError(
          "cannot lower to cert.write32 with non-constant address or value");

    // Get the absolute address, which properly handles row/col if present
    std::optional<uint32_t> absAddress = op.getAbsoluteAddress();
    if (!absAddress)
      return failure();

    uint32_t absoluteAddr = *absAddress;

    // An address that became constant only after resolveRelativeAddresses,
    // by folding or run inlining, still carries its tile coordinates.
    std::optional<uint32_t> col = op.getColumn();
    std::optional<uint32_t> row = op.getRow();
    if (col && row)
      warnOnMismatchedTileBits(op, *address, *col, *row);

    rewriter.replaceOpWithNewOp<AIEX::CertWrite32Op>(op, absoluteAddr, *value);
    return success();
  }
};

struct NpuMaskWrite32ToCertMaskWrite32
    : OpConversionPattern<AIEX::NpuMaskWrite32Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuMaskWrite32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    std::optional<uint32_t> address =
        AIEX::getConstantIntOperand(op.getAddress());
    std::optional<uint32_t> mask = AIEX::getConstantIntOperand(op.getMask());
    std::optional<uint32_t> value = AIEX::getConstantIntOperand(op.getValue());
    if (!address || !mask || !value)
      return op.emitOpError(
          "cannot lower to cert.maskwrite32 with non-constant "
          "address, mask, or value");

    // Get the absolute address, which properly handles row/col if present
    std::optional<uint32_t> absAddress = op.getAbsoluteAddress();
    if (!absAddress)
      return failure();

    uint32_t absoluteAddr = *absAddress;

    std::optional<uint32_t> col = op.getColumn();
    std::optional<uint32_t> row = op.getRow();
    if (col && row)
      warnOnMismatchedTileBits(op, *address, *col, *row);

    rewriter.replaceOpWithNewOp<AIEX::CertMaskWrite32Op>(op, absoluteAddr,
                                                         *mask, *value);
    return success();
  }
};

struct NpuMaskPollToCertMaskPoll32 : OpConversionPattern<AIEX::NpuMaskPollOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuMaskPollOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<uint32_t> address =
        AIEX::getConstantIntOperand(op.getAddress());
    std::optional<uint32_t> mask = AIEX::getConstantIntOperand(op.getMask());
    std::optional<uint32_t> value = AIEX::getConstantIntOperand(op.getValue());
    if (!address || !mask || !value)
      return op.emitOpError("cannot lower to cert.maskpoll32 with non-constant "
                            "address, mask, or value");

    std::optional<uint32_t> absAddress = op.getAbsoluteAddress();
    if (!absAddress)
      return failure();

    rewriter.replaceOpWithNewOp<AIEX::CertMaskPoll32Op>(op, *absAddress, *mask,
                                                        *value);
    return success();
  }
};

struct NpuBlockWriteToCertUcDma : OpConversionPattern<AIEX::NpuBlockWriteOp> {
  // nextChainId is owned by the caller and shared by every rewrite in one
  // conversion, so each name search resumes after the last name allocated.
  // symbolTable is the device's; each new chain is added to it.
  NpuBlockWriteToCertUcDma(MLIRContext *ctx, unsigned &nextChainId,
                           SymbolTable &symbolTable)
      : OpConversionPattern(ctx), nextChainId(nextChainId),
        symbolTable(symbolTable) {}

  LogicalResult
  matchAndRewrite(AIEX::NpuBlockWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    memref::GetGlobalOp dataOperand =
        dyn_cast_or_null<memref::GetGlobalOp>(op.getData().getDefiningOp());
    if (!dataOperand)
      return failure();
    MemRefType dataType = dataOperand.getResult().getType();
    uint32_t dataSize = dataType.getNumElements();
    // An empty copy is a no-op, and AIEBU rejects a descriptor whose payload
    // label has no data.
    if (dataSize == 0) {
      rewriter.eraseOp(op);
      return success();
    }

    std::string symbolName = "chain_" + std::to_string(nextChainId++);
    while (symbolTable.lookup(symbolName))
      symbolName = "chain_" + std::to_string(nextChainId++);

    // Create a new uc_dma_write_des_sync operation
    rewriter.replaceOpWithNewOp<AIEX::CertUcDmaWriteDesSyncOp>(
        op, symbolName, op->hasAttr(kChainStart));

    // Create the uc_dma_chain operation
    // Find the nearest device to insert the chain
    auto parentDevice = op->getParentOfType<AIE::DeviceOp>();
    if (!parentDevice) {
      // No parent device - this shouldn't happen but handle gracefully
      return failure();
    }

    // Insert after the last existing uc_dma_chain (before any pages/jobs),
    // preserving the order of blockwrite ops. Globals are allowed to precede
    // the chains, so skip over them too. The previous chain ends that leading
    // run, so resume the scan there instead of at the start of the body.
    Block *deviceBody = parentDevice.getBody();
    Operation *insertAfter = nullptr;
    Block::iterator it = deviceBody->begin();
    if (lastChain && lastChain->getBlock() == deviceBody) {
      insertAfter = lastChain;
      it = std::next(Block::iterator(lastChain));
    }
    for (; it != deviceBody->end() &&
           isa<AIEX::CertUcDmaChainOp, memref::GlobalOp>(*it);
         ++it)
      insertAfter = &*it;
    if (insertAfter)
      rewriter.setInsertionPointAfter(insertAfter);
    else
      rewriter.setInsertionPointToStart(deviceBody);

    auto symbolAttr = rewriter.getStringAttr(symbolName);
    auto chainOp =
        AIEX::CertUcDmaChainOp::create(rewriter, op.getLoc(), symbolAttr);
    symbolTable.insert(chainOp);
    lastChain = chainOp;

    Block *bb = new Block();
    chainOp.getRegion().push_back(bb);
    rewriter.setInsertionPointToStart(bb);
    AIEX::CertUcDmaBdOp::create(rewriter, op.getLoc(), dataOperand.getName(),
                                op.getAddress(), dataSize, false);

    AIEX::CertUcDmaChainOp::ensureTerminator(chainOp.getBody(), rewriter,
                                             op->getLoc());
    return success();
  }

  unsigned &nextChainId;
  SymbolTable &symbolTable;
  mutable Operation *lastChain = nullptr;
};

struct NpuSyncToCertWaitTCTS : OpConversionPattern<AIEX::NpuSyncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuSyncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<uint32_t> rowOpt = AIEX::getConstantIntOperand(op.getRow());
    std::optional<uint32_t> colOpt =
        AIEX::getConstantIntOperand(op.getColumn());
    std::optional<uint32_t> channelOpt =
        AIEX::getConstantIntOperand(op.getChannel());
    std::optional<uint32_t> directionOpt =
        AIEX::getConstantIntOperand(op.getDirection());
    if (!rowOpt || !colOpt || !channelOpt || !directionOpt)
      return op.emitOpError(
          "cannot lower to cert.wait_tcts with non-constant sync parameters");
    uint32_t row = *rowOpt;
    uint32_t col = *colOpt;

    // These are the shift amounts from the tct packet format in the
    // architecture spec. The firmware expects the row and column packed and
    // shifted down to zero.
    const int row_id_shift = 16;
    const int col_id_shift = 21;
    uint16_t tile_id = col << (col_id_shift - row_id_shift) | row;
    uint32_t channel = *channelOpt;
    uint32_t direction = *directionOpt;

    std::optional<AIE::DMAChannelDir> dir =
        AIE::symbolizeDMAChannelDir(direction);
    if (!dir)
      return op.emitOpError("invalid DMA channel direction ")
             << direction << " in NpuSyncToCertWaitTCTS conversion";
    std::optional<uint32_t> actor =
        AIE::getTargetModel(op).getDmaTctActorId(col, row, *dir, channel);
    if (!actor) {
      op.emitError("invalid DMA channel ")
          << channel << " for " << AIE::stringifyDMAChannelDir(*dir)
          << " direction in NpuSyncToCertWaitTCTS conversion";
      return failure();
    }

    uint8_t actor_id = static_cast<uint8_t>(*actor);
    uint8_t num_tcts = 1;
    rewriter.replaceOpWithNewOp<AIEX::CertWaitTCTSOp>(op, tile_id, actor_id,
                                                      num_tcts);
    return success();
  }
};

struct NpuLoadPdiToCertLoadPdi : OpConversionPattern<AIEX::NpuLoadPdiOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuLoadPdiOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Get the device reference
    auto deviceRef = op.getDeviceRef();
    if (!deviceRef)
      return failure();

    StringRef deviceSymName = *deviceRef;

    // Find parent device to get unique PDI ID
    auto parentDevice = op->getParentOfType<AIE::DeviceOp>();
    if (!parentDevice)
      return failure();

    // Assign a PDI ID, reusing an existing one for this device if present.
    uint32_t pdiId = getOrAssignPdiId(parentDevice, deviceSymName);

    // Replace with cert.load_pdi
    rewriter.replaceOpWithNewOp<AIEX::CertLoadPdiOp>(
        op, rewriter.getUI32IntegerAttr(pdiId),
        FlatSymbolRefAttr::get(rewriter.getContext(), deviceSymName));

    return success();
  }
};

struct RunOpInlining : OpRewritePattern<AIEX::RunOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AIEX::RunOp op,
                                PatternRewriter &rewriter) const override {
    // Get the callee runtime sequence
    AIE::RuntimeSequenceOp calleeRuntimeSequence =
        op.getCalleeRuntimeSequenceOp();
    if (!calleeRuntimeSequence)
      return failure();

    // Get the callee body region
    Region &calleeBody = calleeRuntimeSequence.getBody();

    // Create argument mapping from run op arguments to callee parameters
    IRMapping argMap;
    ValueRange values = op.getArgs();
    if (values.size() != calleeBody.getNumArguments()) {
      op.emitError("number of run op arguments (")
          << values.size()
          << ") does not match number of callee runtime sequence "
             "arguments ("
          << calleeBody.getNumArguments() << ")";
      return failure();
    }
    for (unsigned i = 0, n = calleeBody.getNumArguments(); i < n; i++) {
      BlockArgument arg = calleeBody.getArgument(i);
      Value val = values[i];
      argMap.map(arg, val);
    }

    // Clone operations from callee into current location
    rewriter.setInsertionPoint(op);
    for (Operation &o : calleeBody.front().getOperations()) {
      // Skip the terminator
      if (isa<AIE::EndOp>(o))
        continue;
      rewriter.clone(o, argMap);
    }

    // Erase the run op
    rewriter.eraseOp(op);

    return success();
  }
};

struct ConfigureOpToCertSection : OpRewritePattern<AIEX::ConfigureOp> {
  using OpRewritePattern::OpRewritePattern;

  // Clone the configure body at the rewriter's insertion point. The body is
  // an optional region, so `aiex.configure @device {}` has no block to clone.
  static void cloneConfigureBody(AIEX::ConfigureOp op,
                                 PatternRewriter &rewriter) {
    if (op.getRegion().empty())
      return;
    IRMapping bodyMapper;
    for (Operation &o : op.getRegion().front().getOperations()) {
      if (isa<AIE::EndOp>(o))
        continue;
      rewriter.clone(o, bodyMapper);
    }
  }

  LogicalResult matchAndRewrite(AIEX::ConfigureOp op,
                                PatternRewriter &rewriter) const override {
    // A run resolves its callee through the enclosing configure, so the
    // configure is lowered only once RunOpInlining has expanded its runs.
    if (!op.getRegion().getOps<AIEX::RunOp>().empty())
      return failure();

    // Get the referenced device
    AIE::DeviceOp referencedDevice = op.getReferencedDeviceOp();
    if (!referencedDevice)
      return failure();

    // Get the device's symbol name for the section
    StringRef deviceSymName = referencedDevice.getSymName();

    // Find the parent DeviceOp to insert the section into
    auto parentDevice = op->getParentOfType<AIE::DeviceOp>();
    if (!parentDevice)
      return failure();

    // Check if section already exists (avoid creating duplicates)
    auto existingSection = dyn_cast_if_present<AIEX::CertSectionOp>(
        parentDevice.lookupSymbol(deviceSymName));
    if (existingSection) {
      // Section already exists, just create load_pdi at call site, reusing the
      // PDI ID already assigned to this section (or assigning a new one).
      uint32_t pdiId = getOrAssignPdiId(parentDevice, deviceSymName);

      rewriter.setInsertionPoint(op);
      AIEX::CertLoadPdiOp::create(
          rewriter, op.getLoc(), rewriter.getUI32IntegerAttr(pdiId),
          FlatSymbolRefAttr::get(rewriter.getContext(), deviceSymName));

      // Clone configure body operations after the load_pdi
      cloneConfigureBody(op, rewriter);

      rewriter.eraseOp(op);
      return success();
    }

    // Create cert.section with the device symbol name
    rewriter.setInsertionPoint(parentDevice.getBody()->getTerminator());
    auto sectionOp = AIEX::CertSectionOp::create(
        rewriter, op.getLoc(), rewriter.getStringAttr(deviceSymName));

    // Create the section body with a page containing a job
    Block *sectionBlock = new Block();
    sectionOp.getBody().push_back(sectionBlock);
    rewriter.setInsertionPointToStart(sectionBlock);

    // Create page within section
    auto pageOp = AIEX::CertPageOp::create(rewriter, op.getLoc());
    Block *pageBlock = new Block();
    pageOp.getBody().push_back(pageBlock);
    rewriter.setInsertionPointToStart(pageBlock);

    // Create job within page - assign unique job ID across all devices
    // Find the maximum job ID in the parent device
    uint32_t maxJobId = 0;
    parentDevice.walk([&](AIEX::CertJobOp certJobOp) {
      maxJobId = std::max(maxJobId, certJobOp.getJobId());
    });
    uint32_t sectionJobId = maxJobId + 1;

    auto jobOp = AIEX::CertJobOp::create(rewriter, op.getLoc(), sectionJobId);
    Block *jobBlock = new Block();
    jobOp.getBody().push_back(jobBlock);
    rewriter.setInsertionPointToStart(jobBlock);

    // Find the "configure" sequence content from the referenced device
    // It could be either:
    // 1. Still the generated configuration sequence (if that device hasn't
    // been processed yet)
    // 2. Already converted to cert.page/cert.job (if that device was processed
    // first)

    AIE::RuntimeSequenceOp configureSeq =
        findGeneratedConfigure(referencedDevice);

    if (configureSeq) {
      // Clone operations from the "configure" runtime_sequence. An empty
      // sequence (`{}`) has no block, and leaves the section job empty.
      IRMapping mapper;
      if (!configureSeq.getRegion().empty()) {
        for (Operation &o : configureSeq.getRegion().front().getOperations()) {
          if (isa<AIE::EndOp>(o))
            continue;
          rewriter.clone(o, mapper);
        }
      }
    } else {
      // "configure" was already converted - find the first cert.page
      // (configuration page)
      AIEX::CertPageOp configPage = nullptr;
      for (auto &op : referencedDevice.getBody()->getOperations()) {
        if (auto page = dyn_cast<AIEX::CertPageOp>(op)) {
          configPage = page;
          break; // Take first page (configure)
        }
      }

      if (configPage) {
        // Clone operations from the config page's job
        IRMapping mapper;
        for (auto &op : configPage.getBody().front().getOperations()) {
          if (auto job = dyn_cast<AIEX::CertJobOp>(op)) {
            for (Operation &jobOp : job.getBody().front().getOperations()) {
              if (isa<AIE::EndOp>(jobOp))
                continue;
              rewriter.clone(jobOp, mapper);
            }
            break; // Only clone first job
          }
        }
      }
    }

    // Ensure terminators
    AIEX::CertJobOp::ensureTerminator(jobOp.getBody(), rewriter, op.getLoc());
    AIEX::CertPageOp::ensureTerminator(pageOp.getBody(), rewriter, op.getLoc());
    AIEX::CertSectionOp::ensureTerminator(sectionOp.getBody(), rewriter,
                                          op.getLoc());

    // At the configure call site, replace with load_pdi, reusing the PDI ID
    // already assigned to this device if present (or assigning a new one).
    uint32_t pdiId = getOrAssignPdiId(parentDevice, deviceSymName);

    rewriter.setInsertionPoint(op);
    AIEX::CertLoadPdiOp::create(
        rewriter, op.getLoc(), rewriter.getUI32IntegerAttr(pdiId),
        FlatSymbolRefAttr::get(rewriter.getContext(), deviceSymName));

    // Clone configure body operations after the load_pdi
    // Operations that reference external values were not cloned into the
    // section, so we clone them here into the main control flow
    cloneConfigureBody(op, rewriter);

    // Erase the original configure op
    rewriter.eraseOp(op);
    return success();
  }
};

// The blockwrite that loads the BD an address_patch patches: the nearest
// preceding blockwrite, when it targets the patched BD.
static AIEX::NpuBlockWriteOp
findPatchedBlockWrite(AIEX::NpuAddressPatchOp patch) {
  const auto &tm = AIE::getTargetModel(patch);
  uint32_t addr = patch.getAddr();
  auto [col, row] = tm.getTileFromAddress(addr);
  if (!tm.isValidTile({col, row}))
    return {};
  for (Block::iterator it(patch); it != patch->getBlock()->begin();) {
    auto blockWrite = dyn_cast<AIEX::NpuBlockWriteOp>(*--it);
    if (!blockWrite)
      continue;
    if (blockWrite.getAddress() + tm.getDmaBdAddressOffset(col, row) != addr)
      return {};
    return blockWrite;
  }
  return {};
}

// apply_offset_57 names an argument by its first 32-bit register, 2 * arg_idx,
// in a 16-bit field, and reserves the index 0xFFFF for the control code's own
// address. So the largest usable arg_idx is the one whose double still fits.
static constexpr uint32_t kMaxApplyOffsetArgIdx = 0x7FFF;

// An address_patch writes buffer address + arg_plus into a BD register, but
// cert.apply_offset_57 adds the buffer address to the BD template in memory.
// So before conversion the patched template word must hold arg_plus, and the
// template must belong to its blockwrite alone: dma-to-npu shares identical
// templates between BDs, and a shared one would accumulate every BD's address.
static LogicalResult prepareAddressPatchTemplates(AIE::DeviceOp device) {
  LogicalResult result = success();
  SymbolTable symbols(device);
  // Count each global's symbol uses once, then keep the counts current as
  // getters are added and erased. Asking SymbolTable per patch walks the whole
  // device each time, which is quadratic in the number of patched BDs. With no
  // counts (an op with unknown symbol uses), every patched template is copied.
  std::optional<llvm::DenseMap<StringAttr, unsigned>> symbolUseCounts;
  if (auto uses = SymbolTable::getSymbolUses(&device.getRegion())) {
    symbolUseCounts.emplace();
    for (const SymbolTable::SymbolUse &use : *uses)
      ++(*symbolUseCounts)[use.getSymbolRef().getRootReference()];
  }
  SmallVector<AIEX::NpuAddressPatchOp> patches;
  device.walk([&](AIEX::NpuAddressPatchOp patch) { patches.push_back(patch); });
  for (AIEX::NpuAddressPatchOp patch : patches) {
    std::optional<uint32_t> argIdx = patch.getArgIdx();
    if (argIdx && *argIdx > kMaxApplyOffsetArgIdx) {
      patch.emitError("arg_idx ")
          << *argIdx << " does not fit apply_offset_57's 16-bit argument "
          << "offset; the largest is " << kMaxApplyOffsetArgIdx;
      result = failure();
      continue;
    }
    AIEX::NpuBlockWriteOp blockWrite = findPatchedBlockWrite(patch);
    if (!blockWrite)
      continue;
    auto getGlobal = dyn_cast_or_null<memref::GetGlobalOp>(
        blockWrite.getData().getDefiningOp());
    if (!getGlobal)
      continue;
    auto global = symbols.lookup<memref::GlobalOp>(getGlobal.getName());
    if (!global)
      continue;
    std::optional<Attribute> initialValue = global.getInitialValue();
    auto words = initialValue ? dyn_cast<DenseIntElementsAttr>(*initialValue)
                              : DenseIntElementsAttr();
    if (!words)
      continue;

    if (!patch.getArgIdx()) {
      patch.emitError("cert lowering requires an address_patch with arg_idx");
      result = failure();
      continue;
    }
    APInt argPlus;
    if (!matchPattern(patch.getArgPlus(), m_ConstantInt(&argPlus))) {
      patch.emitError("cert lowering requires a constant arg_plus: "
                      "apply_offset_57 cannot add a runtime offset");
      result = failure();
      continue;
    }
    // An i32 arg_plus is unsigned, so any value fits; a negative i64 has 64
    // active bits and is rejected.
    if (argPlus.getActiveBits() > 32) {
      patch.emitError("arg_plus ")
          << argPlus.getSExtValue()
          << " does not fit the BD's 32-bit address word";
      result = failure();
      continue;
    }
    unsigned word = (patch.getAddr() - blockWrite.getAddress()) / 4;
    if (word >= words.getNumElements())
      continue;

    // Give this blockwrite a private template if anything else uses it,
    // whether through another getter or through this one (after CSE).
    if (!symbolUseCounts ||
        symbolUseCounts->lookup(global.getSymNameAttr()) != 1 ||
        !getGlobal->hasOneUse()) {
      OpBuilder builder(global);
      auto copy = cast<memref::GlobalOp>(builder.clone(*global));
      // insert renames the copy, so count it under its new name.
      StringAttr copyName = symbols.insert(copy);
      OpBuilder atBlockWrite(blockWrite);
      auto privateGet =
          memref::GetGlobalOp::create(atBlockWrite, getGlobal.getLoc(),
                                      getGlobal.getType(), copy.getSymName());
      blockWrite.getDataMutable().assign(privateGet);
      if (symbolUseCounts)
        (*symbolUseCounts)[copyName] = 1;
      if (getGlobal->use_empty()) {
        if (symbolUseCounts)
          --(*symbolUseCounts)[global.getSymNameAttr()];
        getGlobal->erase();
      }
      global = copy;
    }

    auto values = llvm::to_vector(words.getValues<APInt>());
    values[word] = argPlus.zextOrTrunc(values[word].getBitWidth());
    global.setInitialValueAttr(
        DenseIntElementsAttr::get(words.getType(), values));
  }
  return result;
}

struct NpuAddressPatchToCertApplyOffset57
    : OpConversionPattern<AIEX::NpuAddressPatchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AIEX::NpuAddressPatchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    AIEX::NpuBlockWriteOp blockWriteOp = findPatchedBlockWrite(op);
    std::optional<uint32_t> argIdx = op.getArgIdx();
    if (!blockWriteOp || !argIdx)
      return failure();
    auto getGlobalOp =
        dyn_cast<memref::GetGlobalOp>(blockWriteOp.getData().getDefiningOp());
    if (!getGlobalOp)
      return failure();
    rewriter.setInsertionPoint(blockWriteOp);
    rewriter.replaceOpWithNewOp<AIEX::CertApplyOffset57Op>(
        op, getGlobalOp.getName(), 1, *argIdx);
    return success();
  }
};

// Returns the enqueue that MergeConsecutiveCertUcDmaWriteDesSyncOps would fold
// into `op`, or null; null for a `new_chain` enqueue. The AIE4 page cost model
// calls this too, so pricing and merging agree.
//
// Merging moves the earlier enqueue to `op`'s position, so only cert.nop (no
// side effects) may lie between them; any other op, including ops added to the
// dialect later, blocks the merge. Both chains must be referenced only by these
// two enqueues, because the merge rewrites one chain and erases the other.
static AIEX::CertUcDmaWriteDesSyncOp
findMergeablePrevious(AIEX::CertUcDmaWriteDesSyncOp op,
                      const SymbolTable &symbolTable,
                      const llvm::DenseMap<StringAttr, unsigned> &useCounts) {
  if (op.getNewChain())
    return nullptr;
  Block::iterator it(op);
  AIEX::CertUcDmaWriteDesSyncOp prev = nullptr;
  while (it != op->getBlock()->begin() && !prev) {
    --it;
    prev = dyn_cast<AIEX::CertUcDmaWriteDesSyncOp>(&*it);
    if (!prev && !isa<AIEX::CertNopOp>(&*it))
      return nullptr;
  }
  if (!prev)
    return nullptr;
  auto chain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(op.getSymbol());
  auto prevChain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(prev.getSymbol());
  if (!chain || !prevChain)
    return nullptr;
  if (useCounts.lookup(chain.getSymNameAttr()) != 1 ||
      useCounts.lookup(prevChain.getSymNameAttr()) != 1)
    return nullptr;
  return prev;
}

struct MergeConsecutiveCertUcDmaWriteDesSyncOps
    : OpRewritePattern<AIEX::CertUcDmaWriteDesSyncOp> {
  // symbolTable is the device's. useCounts holds the symbol uses in the device,
  // counted once up front: a merge erases the earlier chain and its one
  // enqueue and moves no other chain reference.
  MergeConsecutiveCertUcDmaWriteDesSyncOps(
      MLIRContext *context, SymbolTable &symbolTable,
      llvm::DenseMap<StringAttr, unsigned> &useCounts)
      : OpRewritePattern(context), symbolTable(symbolTable),
        useCounts(useCounts) {}

  LogicalResult matchAndRewrite(AIEX::CertUcDmaWriteDesSyncOp op,
                                PatternRewriter &rewriter) const override {
    auto prevWriteDesSync = findMergeablePrevious(op, symbolTable, useCounts);
    if (!prevWriteDesSync)
      return failure();
    auto chain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(op.getSymbol());
    auto prevChain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(
        prevWriteDesSync.getSymbol());

    // On AIE4 the merge needs no size limit: it runs after page splitting,
    // stays within one page and only removes an enqueue, and the splitter
    // already priced the merged form.
    if (!isa<AIE::AIE4TargetModel>(
            op->getParentOfType<AIE::DeviceOp>().getTargetModel())) {
      // Compute the size of the current and previous chains. If their combined
      // data size is greater than the cert page size, then we cannot merge
      // them.
      //
      // A chain costs 16 bytes of descriptor per BD on top of the BD's payload
      // -- the same accounting updateCostForOp (the page splitter's
      // authoritative cost model) uses. Charging payload only under-reports a
      // chain by 16 bytes per BD, which for many small BDs is most of its real
      // size.
      auto chainSize = [](AIEX::CertUcDmaChainOp c) {
        uint32_t size = 0;
        for (auto bdOp : c.getBody().front().getOps<AIEX::CertUcDmaBdOp>())
          size +=
              bdOp.getLength() * sizeof(int) + 16; // payload + bd descriptor
        return size;
      };
      if ((chainSize(chain) + chainSize(prevChain)) >= cert_page_size)
        return failure();
    }

    // The merged enqueue starts where the earlier one did.
    if (prevWriteDesSync.getNewChain())
      rewriter.modifyOpInPlace(op, [&] { op.setNewChain(true); });

    IRMapping map;
    rewriter.setInsertionPointToStart(&chain.getBody().front());
    for (auto &o : prevChain.getBody().front().getOperations()) {
      auto bdOp = dyn_cast<AIEX::CertUcDmaBdOp>(o);
      if (!bdOp)
        continue;
      AIEX::CertUcDmaBdOp::create(
          rewriter, bdOp.getLoc(), bdOp.getRemoteAddress(),
          bdOp.getLocalAddress(), bdOp.getLength(), true);
    }
    useCounts.erase(prevChain.getSymNameAttr());
    symbolTable.remove(prevChain);
    rewriter.eraseOp(prevChain);
    rewriter.eraseOp(prevWriteDesSync);
    return success();
  }

  SymbolTable &symbolTable;
  llvm::DenseMap<StringAttr, unsigned> &useCounts;
};

struct SplitNpuBlockWriteOpPattern : OpRewritePattern<AIEX::NpuBlockWriteOp> {
  // The pattern runs over the module, so it keeps a table per device and adds
  // the globals it creates to it.
  SplitNpuBlockWriteOpPattern(MLIRContext *context,
                              SymbolTableCollection &symbolTables)
      : OpRewritePattern(context), symbolTables(symbolTables) {}

  LogicalResult matchAndRewrite(AIEX::NpuBlockWriteOp op,
                                PatternRewriter &rewriter) const override {

    memref::GetGlobalOp dataOperand =
        dyn_cast_or_null<memref::GetGlobalOp>(op.getData().getDefiningOp());
    if (!dataOperand)
      return failure();

    MemRefType dataType = dataOperand.getResult().getType();
    uint32_t dataSize = dataType.getNumElements();

    uint32_t dataSizeBytes = dataSize * sizeof(int);
    if (dataSizeBytes < cert_page_size)
      return failure();

    auto loc = op.getLoc();

    // Calculate split point (split roughly in half)
    uint32_t splitElements = dataSize / 2;
    uint32_t firstChunkSize = splitElements;
    uint32_t secondChunkSize = dataSize - splitElements;

    // Find the original memref.global operation
    auto deviceOp = op->getParentOfType<AIE::DeviceOp>();
    SymbolTable &symbolTable = symbolTables.getSymbolTable(deviceOp);
    auto originalGlobal =
        symbolTable.lookup<memref::GlobalOp>(dataOperand.getName());
    if (!originalGlobal)
      return failure();

    // Get the original data attribute
    auto originalData = originalGlobal.getInitialValue();
    if (!originalData)
      return failure();

    auto denseData = dyn_cast<DenseIntElementsAttr>(*originalData);
    if (!denseData)
      return failure();

    // Split the data into two chunks
    auto dataValues = denseData.getValues<APInt>();
    std::vector<APInt> firstChunkData(dataValues.begin(),
                                      dataValues.begin() + firstChunkSize);
    std::vector<APInt> secondChunkData(dataValues.begin() + firstChunkSize,
                                       dataValues.end());

    // Create new global operations for the split data
    auto elementType = rewriter.getI32Type();
    auto firstChunkType = MemRefType::get({firstChunkSize}, elementType);
    auto secondChunkType = MemRefType::get({secondChunkSize}, elementType);
    TensorType firstTensorType =
        RankedTensorType::get({firstChunkSize}, elementType);
    TensorType secondTensorType =
        RankedTensorType::get({secondChunkSize}, elementType);

    auto firstChunkAttr =
        DenseIntElementsAttr::get(firstTensorType, firstChunkData);
    auto secondChunkAttr =
        DenseIntElementsAttr::get(secondTensorType, secondChunkData);

    // Generate unique names for the new globals
    std::string firstName = dataOperand.getName().str() + "_split_0";
    std::string secondName = dataOperand.getName().str() + "_split_1";

    // Ensure unique names
    int counter = 0;
    while (symbolTable.lookup(firstName)) {
      firstName =
          dataOperand.getName().str() + "_split_0_" + std::to_string(counter++);
    }
    counter = 0;
    while (symbolTable.lookup(secondName)) {
      secondName =
          dataOperand.getName().str() + "_split_1_" + std::to_string(counter++);
    }

    // Create the new global operations
    rewriter.setInsertionPoint(originalGlobal);
    auto firstGlobal = memref::GlobalOp::create(
        rewriter, loc, firstName, rewriter.getStringAttr("private"),
        firstChunkType, firstChunkAttr, true, nullptr);
    symbolTable.insert(firstGlobal);

    auto secondGlobal = memref::GlobalOp::create(
        rewriter, loc, secondName, rewriter.getStringAttr("private"),
        secondChunkType, secondChunkAttr, true, nullptr);
    symbolTable.insert(secondGlobal);

    // Create get_global operations for the new data
    rewriter.setInsertionPoint(op);

    auto firstGetGlobal =
        memref::GetGlobalOp::create(rewriter, loc, firstChunkType, firstName);
    auto secondGetGlobal =
        memref::GetGlobalOp::create(rewriter, loc, secondChunkType, secondName);

    uint32_t baseAddr = op.getAddress();

    auto first = AIEX::NpuBlockWriteOp::create(rewriter, loc, baseAddr,
                                               firstGetGlobal.getResult(),
                                               nullptr, nullptr, nullptr);
    if (Attribute start = op->getAttr(kChainStart))
      first->setAttr(kChainStart, start);

    AIEX::NpuBlockWriteOp::create(rewriter, loc, baseAddr + firstChunkSize * 4,
                                  secondGetGlobal.getResult(), nullptr, nullptr,
                                  nullptr);

    // Replace the original operation
    rewriter.eraseOp(op);

    LLVM_DEBUG(llvm::outs()
               << "Split NpuBlockWriteOp with data size: " << dataSizeBytes
               << " bytes into chunks of " << firstChunkSize << " and "
               << secondChunkSize << " elements\n");

    return success();
  }

  SymbolTableCollection &symbolTables;
};

// Whether `entry`'s program loads a device other than itself.
static bool loadsOtherDevice(AIE::DeviceOp entry) {
  StringRef self = entry.getSymName();
  return entry
      .walk([&](Operation *op) {
        std::optional<StringRef> loaded;
        if (auto configure = dyn_cast<AIEX::ConfigureOp>(op))
          loaded = configure.getSymbol();
        else if (auto load = dyn_cast<AIEX::NpuLoadPdiOp>(op))
          loaded = load.getDeviceRef();
        else if (auto load = dyn_cast<AIEX::CertLoadPdiOp>(op))
          loaded = load.getSymbol();
        return loaded && *loaded != self ? WalkResult::interrupt()
                                         : WalkResult::advance();
      })
      .wasInterrupted();
}

// Whether `entry`'s program writes another device's configuration in line.
static bool writesOtherDeviceInLine(AIE::DeviceOp entry) {
  return entry
      .walk([&](AIEX::NpuWriteConfigOp write) {
        return write.getDeviceRef() != entry.getSymName()
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

// Whether `entry` has configuration of its own, counting the partition reset
// prependPartitionReset adds to a generated sequence.
static bool hasOwnConfiguration(AIE::DeviceOp entry) {
  AIE::RuntimeSequenceOp configure = findGeneratedConfigure(entry);
  if (configure)
    return !AIE::isPureDispatcher(entry) ||
           (!configure.getBody().empty() &&
            !configure.getBody().front().empty());
  for (auto seq : entry.getBody()->getOps<AIE::RuntimeSequenceOp>())
    if (seq.getSymName() == "configure")
      return llvm::any_of(seq.getBody().getOps(),
                          [](Operation &op) { return !isa<AIE::EndOp>(op); });
  return false;
}

static bool usesOtherUcs(AIE::DeviceOp entry) {
  return entry
      .walk([](Operation *op) {
        if (auto group = dyn_cast<AIEX::CertAttachToGroupOp>(op))
          if (group.getGroupId() != 0)
            return WalkResult::interrupt();
        if (auto page = dyn_cast<AIEX::CertPageOp>(op))
          if (page.getPlacement().value_or(0) != 0)
            return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

// Rewrite each tile- or buffer-relative write32, maskwrite32, maskpoll and
// blockwrite to the absolute address it targets, so that splitting,
// address_patch matching and lowering all use the raw address. This runs before
// configure sequences are cloned into another device, where the buffer symbol
// would no longer resolve.
static LogicalResult resolveRelativeAddresses(AIE::DeviceOp device) {
  AIE::NamedOpTable names(device);
  LogicalResult result = success();
  auto isRelative = [](auto op) {
    return op.getBuffer() || (op.getColumn() && op.getRow());
  };
  auto dropRelative = [](auto op) {
    op.removeBufferAttr();
    op.removeColumnAttr();
    op.removeRowAttr();
  };
  // These take the address as an operand. A runtime address is left to the
  // lowering, which rejects it.
  auto resolveOperand = [&](auto op, bool warnOnTileBits) {
    if (!isRelative(op))
      return;
    std::optional<uint32_t> offset =
        AIEX::getConstantIntOperand(op.getAddress());
    if (!offset)
      return;
    std::optional<uint32_t> address = op.getAbsoluteAddress(&names);
    if (!address) {
      result = failure();
      return;
    }
    std::optional<uint32_t> col = op.getColumn();
    std::optional<uint32_t> row = op.getRow();
    if (warnOnTileBits && col && row)
      warnOnMismatchedTileBits(op, *offset, *col, *row);
    OpBuilder builder(op);
    Value absolute = arith::ConstantOp::create(
        builder, op.getLoc(),
        builder.getI32IntegerAttr(static_cast<int32_t>(*address)));
    op.getAddressMutable().set(absolute);
    dropRelative(op);
  };
  device.walk([&](Operation *op) {
    if (auto write = dyn_cast<AIEX::NpuWrite32Op>(op)) {
      resolveOperand(write, /*warnOnTileBits=*/true);
    } else if (auto write = dyn_cast<AIEX::NpuMaskWrite32Op>(op)) {
      resolveOperand(write, /*warnOnTileBits=*/true);
    } else if (auto poll = dyn_cast<AIEX::NpuMaskPollOp>(op)) {
      resolveOperand(poll, /*warnOnTileBits=*/false);
    } else if (auto write = dyn_cast<AIEX::NpuBlockWriteOp>(op)) {
      if (!isRelative(write))
        return;
      std::optional<uint32_t> address = write.getAbsoluteAddress(&names);
      if (!address) {
        result = failure();
        return;
      }
      write.setAddress(*address);
      dropRelative(write);
    }
  });
  return result;
}

struct AIENpuToCertPass
    : xilinx::AIEX::impl::AIENpuToCertBase<AIENpuToCertPass> {
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // Checked before inlineWriteConfigs turns in-line configuration into
    // plain writes.
    auto entry = moduleOp.lookupSymbol<AIE::DeviceOp>(deviceName);
    if (entry && isa<AIE::AIE4TargetModel>(entry.getTargetModel())) {
      bool writesInLine = writesOtherDeviceInLine(entry);
      // Unlike at a load site, nothing orders uC 0's reset against other uCs.
      if (writesInLine && usesOtherUcs(entry)) {
        entry.emitError("configuration written in line is not supported in a "
                        "program on more than one microcontroller: uC 0 "
                        "would reset and configure columns the other uCs may "
                        "be using");
        return signalPassFailure();
      }
      if ((writesInLine || loadsOtherDevice(entry)) &&
          hasOwnConfiguration(entry)) {
        entry.emitError(
            "the entry device configures resources of its own and also "
            "configures other devices, whose configuration starts with a "
            "reset of the partition that would undo the entry's; move the "
            "entry's resources into a device it configures");
        return signalPassFailure();
      }
    }
    auto convertsConfig = [&](AIE::DeviceOp dev) {
      return configUcDma && isa<AIE::AIE4TargetModel>(dev.getTargetModel());
    };
    // Before inlineWriteConfigs, which hides whether a device is a pure
    // dispatcher, and before the name fallback tags hand-written configuration,
    // which stays as written.
    for (auto dev : moduleOp.getOps<AIE::DeviceOp>()) {
      if (failed(prependPartitionReset(dev)))
        return signalPassFailure();
      AIE::RuntimeSequenceOp configure = findGeneratedConfigure(dev);
      if (convertsConfig(dev) && configure && !AIE::isPureDispatcher(dev)) {
        Block &body = configure.getBody().front();
        ConfigUcDmaWriter(dev).convert(body.begin(), body.begin(), body.end());
      }
    }
    SmallVector<AIE::ClonedConfig> inlined;
    if (failed(AIE::inlineWriteConfigs(moduleOp, &inlined)))
      return signalPassFailure();
    llvm::DenseMap<AIE::DeviceOp, std::unique_ptr<ConfigUcDmaWriter>> writers;
    for (const AIE::ClonedConfig &cloned : inlined) {
      if (!cloned.config.first)
        continue;
      auto dev = cloned.config.first->getParentOfType<AIE::DeviceOp>();
      if (!convertsConfig(dev))
        continue;
      std::unique_ptr<ConfigUcDmaWriter> &writer = writers[dev];
      if (!writer)
        writer = std::make_unique<ConfigUcDmaWriter>(dev);
      Operation *window =
          cloned.reset.first ? cloned.reset.first : cloned.config.first;
      writer->convert(window->getIterator(), cloned.config.first->getIterator(),
                      std::next(cloned.config.last->getIterator()));
    }

    // Collect all devices
    llvm::SmallVector<AIE::DeviceOp, 4> devices;
    for (auto &op : moduleOp.getBody()->getOperations()) {
      if (auto deviceOp = dyn_cast<AIE::DeviceOp>(op)) {
        devices.push_back(deviceOp);
      }
    }

    bool resolved = true;
    for (auto dev : devices)
      resolved &= succeeded(resolveRelativeAddresses(dev));
    if (!resolved)
      return signalPassFailure();

    for (auto dev : devices)
      tagConfigureByName(dev);

    // Process main device first (named "main" or specified by --device-name)
    // so referenced devices' "configure" sequences can be found before they
    // get converted to cert.job
    AIE::DeviceOp mainDevice = nullptr;
    for (auto dev : devices) {
      if (dev.getSymName() == deviceName) {
        mainDevice = dev;
        break;
      }
    }

    if (!mainDevice) {
      moduleOp.emitError("no device found matching --device-name \"")
          << deviceName << "\"";
      signalPassFailure();
      return;
    }

    if (failed(loadEntryConfiguration(mainDevice)))
      return signalPassFailure();

    migrateGlobalsIntoMainDevice(mainDevice, devices);
    processDevice(mainDevice);

    // Then process other devices
    for (auto dev : devices) {
      if (dev != mainDevice) {
        processDevice(dev);
      }
    }

    // Remove absorbed devices (keep only main device)
    // Referenced devices have been absorbed as cert.sections, so remove them
    llvm::SmallVector<AIE::DeviceOp, 4> devicesToRemove;
    for (auto dev : devices) {
      if (dev != mainDevice) {
        devicesToRemove.push_back(dev);
      }
    }

    for (auto dev : devicesToRemove) {
      dev.erase();
    }
  }

  // On AIE4, moves the entry's generated configuration into a cert.section and
  // leaves job 1 as just its LOAD_PDI, which the uC skips while the entry is
  // still loaded. Multi-uC programs keep the configuration as job 1: a LOAD_PDI
  // on uC 0 alone would leave the others out of step at the post-load barrier.
  LogicalResult loadEntryConfiguration(AIE::DeviceOp entry) {
    if (!isa<AIE::AIE4TargetModel>(entry.getTargetModel()))
      return success();
    AIE::RuntimeSequenceOp configure = findGeneratedConfigure(entry);
    if (!configure || configure.getBody().empty())
      return success();
    Block &config = configure.getBody().front();
    if (llvm::all_of(config, [](Operation &op) { return isa<AIE::EndOp>(op); }))
      return success();
    if (usesOtherUcs(entry))
      return success();
    StringRef self = entry.getSymName();
    if (entry.lookupSymbol(self))
      return entry.emitError("a symbol inside the device is named @")
             << self << ", the name of its configuration section";

    OpBuilder builder(entry.getContext());
    Location loc = configure.getLoc();
    builder.setInsertionPoint(entry.getBody()->getTerminator());
    auto section =
        AIEX::CertSectionOp::create(builder, loc, builder.getStringAttr(self));
    section.getBody().push_back(new Block);
    builder.setInsertionPointToStart(&section.getBody().front());
    auto page = AIEX::CertPageOp::create(builder, loc);
    page.getBody().push_back(new Block);
    builder.setInsertionPointToStart(&page.getBody().front());
    uint32_t maxJobId = 0;
    entry.walk([&](AIEX::CertJobOp job) {
      maxJobId = std::max(maxJobId, job.getJobId());
    });
    auto job = AIEX::CertJobOp::create(builder, loc, maxJobId + 1);
    IRMapping mapper;
    configure.getRegion().cloneInto(&job.getBody(), mapper);
    AIEX::CertJobOp::ensureTerminator(job.getBody(), builder, loc);
    AIEX::CertPageOp::ensureTerminator(page.getBody(), builder, loc);
    AIEX::CertSectionOp::ensureTerminator(section.getBody(), builder, loc);

    // A load of the entry heading the program is the same load.
    for (auto seq : entry.getOps<AIE::RuntimeSequenceOp>()) {
      if (seq == configure || seq.getBody().empty())
        continue;
      Block &body = seq.getBody().front();
      if (!body.empty())
        if (auto load = dyn_cast<AIEX::NpuLoadPdiOp>(body.front()))
          if (load.getDeviceRef() == self)
            load.erase();
      break;
    }

    // Erase users before the values they use.
    for (Operation &op :
         llvm::make_early_inc_range(llvm::reverse(config.getOperations())))
      if (!isa<AIE::EndOp>(op))
        op.erase();
    builder.setInsertionPointToStart(&config);
    AIEX::NpuLoadPdiOp::create(
        builder, loc, FlatSymbolRefAttr::get(builder.getContext(), self),
        /*id=*/nullptr, /*size=*/nullptr, /*address=*/nullptr,
        /*expand_mode=*/nullptr);
    return success();
  }

  // Move globals into the surviving device and rename payload references before
  // cloning configure bodies. Reserve device names for sections, including when
  // renaming the main device's globals: processDevice skips names that resolve.
  void migrateGlobalsIntoMainDevice(AIE::DeviceOp mainDevice,
                                    ArrayRef<AIE::DeviceOp> devices) {
    auto isDeviceName = [&](StringRef candidate) {
      return llvm::any_of(devices, [&](AIE::DeviceOp device) {
        return device.getSymName() == candidate;
      });
    };

    // Names and payload uses are indexed once per device and kept current
    // below; scanning the device per global is quadratic in the globals.
    DeviceNames mainNames = collectNames(mainDevice);
    std::optional<PayloadUses> mainUses;
    for (auto global : llvm::to_vector(mainDevice.getOps<memref::GlobalOp>())) {
      StringRef oldName = global.getSymName();
      if (!isDeviceName(oldName))
        continue;
      std::string newName;
      unsigned counter = 0;
      do
        newName = oldName.str() + "_" + std::to_string(counter++);
      while (mainNames.contains(newName) || isDeviceName(newName));
      if (!mainUses)
        mainUses = collectPayloadUses(mainDevice);
      renamePayloadUses(*mainUses, oldName, newName);
      removeName(mainNames, oldName);
      ++mainNames[newName];
      global.setSymName(newName);
    }

    for (auto dev : devices) {
      if (dev == mainDevice)
        continue;
      DeviceNames devNames = collectNames(dev);
      PayloadUses devUses = collectPayloadUses(dev);
      auto globals = llvm::to_vector(dev.getOps<memref::GlobalOp>());
      for (auto global : globals) {
        StringRef oldName = global.getSymName();
        std::string newName = oldName.str();
        unsigned counter = 0;
        // Avoid a temporary collision with another source global: rewriting
        // its uses later would otherwise redirect both payloads to one symbol.
        auto taken = [&](StringRef candidate) {
          return mainNames.contains(candidate) || isDeviceName(candidate) ||
                 (candidate != oldName && devNames.contains(candidate));
        };
        while (taken(newName))
          newName = oldName.str() + "_" + std::to_string(counter++);
        if (newName != oldName) {
          renamePayloadUses(devUses, oldName, newName);
          global.setSymName(newName);
        }
        removeName(devNames, oldName);
        ++mainNames[newName];
        global->moveBefore(mainDevice.getBody(), mainDevice.getBody()->begin());
      }
    }
  }

  // The sym_names of a device's body ops, with their counts. The device
  // verifier rejects duplicates among all of them, including SSA ops such as
  // aie.buffer that the symbol table does not index.
  using DeviceNames = llvm::StringMap<unsigned>;
  static DeviceNames collectNames(AIE::DeviceOp dev) {
    DeviceNames names;
    for (Operation &op : dev.getBody()->getOperations())
      if (auto symName =
              op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
        ++names[symName.getValue()];
    return names;
  }
  static void removeName(DeviceNames &names, StringRef name) {
    auto it = names.find(name);
    if (it != names.end() && --it->second == 0)
      names.erase(it);
  }

  // The ops that reference a payload global, by the name they reference. A
  // generic symbol-use rewrite would also rename same-named device references,
  // such as load_pdi's device_ref, which resolve against the module. Nested
  // symbol tables resolve their own names, so their uses are left alone.
  using PayloadUses = llvm::StringMap<SmallVector<Operation *>>;
  static PayloadUses collectPayloadUses(AIE::DeviceOp dev) {
    PayloadUses uses;
    dev.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op != dev && op->hasTrait<OpTrait::SymbolTable>())
        return WalkResult::skip();
      if (auto get = dyn_cast<memref::GetGlobalOp>(op))
        uses[get.getName()].push_back(op);
      else if (auto bd = dyn_cast<AIEX::CertUcDmaBdOp>(op))
        uses[bd.getRemoteAddress()].push_back(op);
      else if (auto patch = dyn_cast<AIEX::CertApplyOffset57Op>(op))
        uses[patch.getSymbol()].push_back(op);
      return WalkResult::advance();
    });
    return uses;
  }

  // Point the indexed references to `oldName` at `newName`.
  static void renamePayloadUses(PayloadUses &uses, StringRef oldName,
                                StringRef newName) {
    auto it = uses.find(oldName);
    if (it == uses.end())
      return;
    SmallVector<Operation *> ops = std::move(it->second);
    uses.erase(it);
    for (Operation *op : ops) {
      auto newRef = FlatSymbolRefAttr::get(op->getContext(), newName);
      if (auto get = dyn_cast<memref::GetGlobalOp>(op))
        get.setNameAttr(newRef);
      else if (auto bd = dyn_cast<AIEX::CertUcDmaBdOp>(op))
        bd.setRemoteAddressAttr(newRef);
      else if (auto patch = dyn_cast<AIEX::CertApplyOffset57Op>(op))
        patch.setSymbolAttr(newRef);
    }
    llvm::append_range(uses[newName], ops);
  }

  // Absorb each device that an npu.load_pdi in `currentDevice` names as a
  // same-named cert.section built from the device's configuration.
  LogicalResult absorbLoadedDevices(AIE::DeviceOp currentDevice,
                                    ModuleOp moduleOp) {
    // Collect npu.load_pdi operations, before they become cert.load_pdi. An
    // absorbed configuration can load further devices, so its loads are
    // collected too.
    llvm::SmallVector<AIEX::NpuLoadPdiOp, 4> loads;
    auto collectLoads = [&](Operation *root) {
      root->walk([&](AIEX::NpuLoadPdiOp loadPdiOp) {
        if (loadPdiOp.getDeviceRef())
          loads.push_back(loadPdiOp);
      });
    };
    collectLoads(currentDevice);

    OpBuilder builder(&getContext());
    // Worklist in collection order: absorbing a device appends its loads, so
    // `loads` can grow (and reallocate) while it is being walked.
    size_t next = 0;
    while (next < loads.size()) {
      AIEX::NpuLoadPdiOp load = loads[next++];
      std::optional<StringRef> deviceRef = load.getDeviceRef();
      if (!deviceRef)
        continue;
      StringRef refSymName = *deviceRef;
      // Skip if section already exists
      Operation *existing = AIE::lookupNamedOpIn(currentDevice, refSymName);
      if (isa_and_present<AIEX::CertSectionOp>(existing))
        continue;

      // Find referenced device
      AIE::DeviceOp refDevice = nullptr;
      for (auto &op : moduleOp.getBody()->getOperations()) {
        if (auto dev = dyn_cast<AIE::DeviceOp>(op)) {
          if (dev.getSymName() == refSymName) {
            refDevice = dev;
            break;
          }
        }
      }

      if (!refDevice)
        continue;

      // Find the generated configuration sequence
      AIE::RuntimeSequenceOp configureSeq = findGeneratedConfigure(refDevice);

      if (!configureSeq)
        continue;

      // Any other symbol of that name would leave the load without its
      // section.
      if (existing) {
        load.emitError("cannot absorb device @")
            << refSymName << " as a cert.section: @" << refSymName
            << " is already defined by '" << existing->getName() << "'";
        return failure();
      }

      // Create cert.section in current device
      builder.setInsertionPoint(currentDevice.getBody()->getTerminator());
      auto sectionOp = AIEX::CertSectionOp::create(
          builder, configureSeq.getLoc(), builder.getStringAttr(refSymName));

      Block *sectionBlock = new Block();
      sectionOp.getBody().push_back(sectionBlock);
      builder.setInsertionPointToStart(sectionBlock);

      // Create page
      auto pageOp = AIEX::CertPageOp::create(builder, configureSeq.getLoc());
      Block *pageBlock = new Block();
      pageOp.getBody().push_back(pageBlock);
      builder.setInsertionPointToStart(pageBlock);

      // Get unique job ID
      uint32_t maxJobId = 0;
      currentDevice.walk([&](AIEX::CertJobOp certJobOp) {
        maxJobId = std::max(maxJobId, certJobOp.getJobId());
      });

      // Create job
      auto jobOp =
          AIEX::CertJobOp::create(builder, configureSeq.getLoc(), maxJobId + 1);

      // Clone configure sequence body into job
      IRMapping mapper;
      configureSeq.getRegion().cloneInto(&jobOp.getBody(), mapper);

      // Ensure terminators
      AIEX::CertJobOp::ensureTerminator(jobOp.getBody(), builder,
                                        configureSeq.getLoc());
      AIEX::CertPageOp::ensureTerminator(pageOp.getBody(), builder,
                                         configureSeq.getLoc());
      AIEX::CertSectionOp::ensureTerminator(sectionOp.getBody(), builder,
                                            configureSeq.getLoc());
      collectLoads(jobOp);
    }
    return success();
  }

  void processDevice(AIE::DeviceOp currentDevice) {
    auto moduleOp = currentDevice->getParentOfType<ModuleOp>();

    // Inline RunOps and convert ConfigureOps to cert.section + cert.load_pdi.
    // ConfigureOpToCertSection waits for the runs of a configure to be inlined.
    RewritePatternSet p_expand(&getContext());
    p_expand.insert<RunOpInlining, ConfigureOpToCertSection>(&getContext());
    FrozenRewritePatternSet expandPatterns(std::move(p_expand));

    // Absorbing a device can clone in run and configure ops, and expanding
    // those can clone in further loads. Repeat until the expansion that follows
    // an absorption changes nothing.
    bool changed = true;
    while (changed) {
      // Identify and convert referenced "configure" sequences, before the
      // RuntimeSequenceOp conversion runs on other devices.
      if (moduleOp && failed(absorbLoadedDevices(currentDevice, moduleOp)))
        return signalPassFailure();

      if (failed(applyPatternsGreedily(currentDevice, expandPatterns,
                                       GreedyRewriteConfig(), &changed)))
        return signalPassFailure();
    }

    ConversionTarget target(getContext());
    target.addIllegalOp<AIE::RuntimeSequenceOp>();

    target.addLegalOp<AIEX::CertApplyOffset57Op>();
    target.addLegalOp<AIEX::CertJobOp>();
    target.addLegalOp<AIEX::CertPageOp>();
    target.addLegalOp<AIEX::CertSectionOp>();
    target.addLegalOp<AIEX::CertLoadPdiOp>();
    target.addLegalOp<AIEX::CertMaskWrite32Op>();
    target.addLegalOp<AIEX::CertMaskPoll32Op>();
    target.addLegalOp<AIEX::CertUcDmaWriteDesSyncOp>();
    target.addLegalOp<AIEX::CertUcDmaChainOp>();
    target.addLegalOp<AIEX::CertUcDmaBdOp>();
    target.addLegalOp<AIEX::CertWrite32Op>();
    target.addLegalOp<AIEX::CertWaitTCTSOp>();
    target.addLegalOp<AIEX::ConfigureOp>(); // TODO: Convert in separate pass
    target.addLegalDialect<AIE::AIEDialect>();

    RewritePatternSet p0(&getContext());
    p0.insert<RuntimeSequenceToCertJob>(&getContext());

    if (failed(applyPartialConversion(currentDevice, target, std::move(p0))))
      return signalPassFailure();

    if (failed(prepareAddressPatchTemplates(currentDevice)))
      return signalPassFailure();

    target.addIllegalOp<AIEX::NpuAddressPatchOp>();

    // patch conversion must come before blockwrite conversion
    RewritePatternSet p1(&getContext());
    p1.insert<NpuAddressPatchToCertApplyOffset57>(&getContext());

    if (failed(applyPartialConversion(currentDevice, target, std::move(p1))))
      return signalPassFailure();

    // Split oversized NpuBlockWriteOps before lowering them to cert ops
    {
      SymbolTableCollection symbolTables;
      RewritePatternSet p(&getContext());
      p.insert<SplitNpuBlockWriteOpPattern>(&getContext(), symbolTables);
      if (failed(applyPatternsGreedily(getOperation(), std::move(p))))
        signalPassFailure();
    }

    target.addIllegalOp<AIEX::NpuBlockWriteOp>();
    target.addIllegalOp<AIEX::NpuBlockWriteValuesOp>();
    target.addIllegalOp<AIEX::NpuMaskWrite32Op>();
    target.addIllegalOp<AIEX::NpuMaskPollOp>();
    target.addIllegalOp<AIEX::NpuSyncOp>();
    target.addIllegalOp<AIEX::NpuWrite32Op>();
    target.addIllegalOp<AIEX::NpuLoadPdiOp>();

    unsigned nextChainId = 0;
    SymbolTable symbolTable(currentDevice);
    RewritePatternSet p2(&getContext());
    p2.insert<NpuBlockWriteToCertUcDma>(&getContext(), nextChainId,
                                        symbolTable);
    p2.insert<NpuMaskWrite32ToCertMaskWrite32>(&getContext());
    p2.insert<NpuMaskPollToCertMaskPoll32>(&getContext());
    p2.insert<NpuWrite32ToCertWrite32>(&getContext());
    p2.insert<NpuSyncToCertWaitTCTS>(&getContext());
    p2.insert<NpuLoadPdiToCertLoadPdi>(&getContext());

    if (failed(applyPartialConversion(currentDevice, target, std::move(p2))))
      return signalPassFailure();

    // Run the greedy driver with no patterns, purely for its DCE: p2
    // leaves each converted blockwrite's memref.get_global (and any constant
    // feeding it) dead, since the new op references the global by symbol
    // rather than by SSA value. CertJobOp's verifier rejects those ops
    RewritePatternSet cleanup(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(cleanup))))
      return signalPassFailure();

    // Convert referenced devices to cert.sections
    // Now that cert.load_pdi ops exist, find referenced devices and convert
    // their cert jobs into sections in this device
    {
      OpBuilder builder(&getContext());

      // Find all cert.load_pdi in current device
      llvm::SetVector<StringRef> referencedDeviceNames;
      currentDevice.walk([&](AIEX::CertLoadPdiOp loadPdiOp) {
        StringRef refSymName = loadPdiOp.getSymbol();
        if (!currentDevice.lookupSymbol(refSymName))
          referencedDeviceNames.insert(refSymName);
      });

      // For each referenced device, create a section with its cert jobs
      for (StringRef refSymName : referencedDeviceNames) {
        // Find the referenced device
        AIE::DeviceOp refDevice = nullptr;
        for (auto &op : moduleOp.getBody()->getOperations()) {
          if (auto dev = dyn_cast<AIE::DeviceOp>(op)) {
            if (dev.getSymName() == refSymName) {
              refDevice = dev;
              break;
            }
          }
        }

        if (!refDevice)
          continue;

        // Find all cert.page ops in the referenced device that are direct
        // children
        llvm::SmallVector<AIEX::CertPageOp, 4> certPages;
        for (auto &op : refDevice.getBody()->getOperations()) {
          if (auto pageOp = dyn_cast<AIEX::CertPageOp>(op)) {
            certPages.push_back(pageOp);
          }
        }

        if (certPages.empty())
          continue;

        // Create cert.section in current device
        builder.setInsertionPoint(currentDevice.getBody()->getTerminator());
        auto sectionOp = AIEX::CertSectionOp::create(
            builder, refDevice.getLoc(), builder.getStringAttr(refSymName));

        Block *sectionBlock = new Block();
        sectionOp.getBody().push_back(sectionBlock);

        // Clone all cert.page operations into the section
        IRMapping mapper;
        for (auto pageOp : certPages) {
          builder.setInsertionPointToEnd(sectionBlock);
          builder.clone(*pageOp.getOperation(), mapper);
        }

        // Ensure section terminator
        AIEX::CertSectionOp::ensureTerminator(sectionOp.getBody(), builder,
                                              refDevice.getLoc());
      }
    }

    // Clean up unused block arguments from cert.job operations
    currentDevice.walk([&](AIEX::CertJobOp jobOp) {
      Block &jobBlock = jobOp.getBody().front();

      // Remove unused block arguments (in reverse order)
      for (int i = jobBlock.getNumArguments() - 1; i >= 0; --i) {
        BlockArgument arg = jobBlock.getArgument(i);
        if (arg.use_empty()) {
          jobBlock.eraseArgument(i);
        }
      }
    });
  }
};

} // namespace

// The chain a uC DMA push names, synchronous or not.
static StringRef pushedChain(Operation &o) {
  if (auto push = dyn_cast<AIEX::CertUcDmaWriteDesSyncOp>(o))
    return push.getSymbol();
  if (auto push = dyn_cast<AIEX::CertUcDmaWriteDesOp>(o))
    return push.getSymbol();
  return {};
}

// Registers r0..r7 are local to a job. Splitting a job, or moving some of its
// ops into a new job, gives each part its own local registers, so a value
// defined in one part is gone in the other. r8..r23 are shared by all jobs and
// survive both.
static bool isLocalRegister(uint32_t r) { return r < 8; }

// The local registers `o` reads (uses) and writes (defs).
static void collectLocalRegisterDefsUses(Operation &o,
                                         SmallVectorImpl<uint32_t> &uses,
                                         SmallVectorImpl<uint32_t> &defs) {
  auto add = [](SmallVectorImpl<uint32_t> &regs, uint32_t r) {
    if (isLocalRegister(r))
      regs.push_back(r);
  };
  if (auto op = dyn_cast<AIEX::CertUcDmaWriteDesOp>(o)) {
    add(defs, op.getWaitHandle());
  } else if (auto op = dyn_cast<AIEX::CertWaitUcDmaOp>(o)) {
    add(uses, op.getWaitHandle());
  } else if (auto op = dyn_cast<AIEX::CertRead32Op>(o)) {
    add(defs, op.getValue());
  } else if (auto op = dyn_cast<AIEX::CertRead32DOp>(o)) {
    add(uses, op.getAddress());
    add(defs, op.getValue());
  } else if (auto op = dyn_cast<AIEX::CertWrite32DOp>(o)) {
    if (op.getAddressIsReg())
      add(uses, op.getAddress());
    if (op.getValueIsReg())
      add(uses, op.getValue());
  }
}

// A job touching any local register is never split, which keeps every
// definition and use of those registers in one job.
static bool jobUsesLocalRegister(AIEX::CertJobOp job) {
  SmallVector<uint32_t> uses, defs;
  for (Operation &o : job.getBody().front())
    collectLocalRegisterDefsUses(o, uses, defs);
  return !uses.empty() || !defs.empty();
}

// The first local register `ops` reads before defining it: its value comes
// from earlier in the job, so moving `ops` into a new job would lose it.
static std::optional<uint32_t>
findLocalRegisterCrossingIn(ArrayRef<Operation *> ops) {
  llvm::SmallDenseSet<uint32_t> defined;
  SmallVector<uint32_t> uses, defs;
  for (Operation *o : ops) {
    uses.clear();
    defs.clear();
    collectLocalRegisterDefsUses(*o, uses, defs);
    for (uint32_t r : uses)
      if (!defined.contains(r))
        return r;
    defined.insert(defs.begin(), defs.end());
  }
  return std::nullopt;
}

// AIEBU lays down each chain and each payload global once per page, however
// many pushes on that page name them, so data is charged once per page.
struct PageDataSeen {
  llvm::DenseSet<Operation *> chains;
  llvm::DenseSet<Operation *> payloads;
  // Use counts for findMergeablePrevious; null disables merge-aware pricing.
  const llvm::DenseMap<StringAttr, unsigned> *useCounts = nullptr;
};

// A pushed chain's BDs and payloads, charged the first time the page names
// them.
static void addChainDataCost(StringRef sym_name, const SymbolTable &symbolTable,
                             uint32_t &data_cost, PageDataSeen &seen) {
  auto chain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(sym_name);
  if (!chain || !seen.chains.insert(chain).second)
    return;
  for (auto bdOp : chain.getBody().front().getOps<AIEX::CertUcDmaBdOp>()) {
    data_cost += 16; // bd op
    auto global = symbolTable.lookup<memref::GlobalOp>(bdOp.getRemoteAddress());
    if (!global || !seen.payloads.insert(global).second)
      continue;
    auto initVal = global.getInitialValue();
    if (!initVal)
      continue;
    auto data = dyn_cast<DenseIntElementsAttr>(*initVal);
    if (!data)
      continue;
    data_cost += data.getNumElements() * 4; // 4 bytes per element
  }
}

// Instruction sizes follow the AIEBU CERT ISA specification so the running
// total here matches the bytes emitJob actually produces. Keep the cost model
// and emitter in sync when adding a cert op:
// an op the emitter can emit but this function ignores is counted as free,
// which makes the page look smaller than it is.
static void updateCostForOp(Operation &o, const SymbolTable &symbolTable,
                            uint32_t &text_cost, uint32_t &data_cost,
                            PageDataSeen &seen) {
  // Several distinct op kinds share an encoded instruction size below --
  // an instruction-size table, not a copy-paste clone.
  // NOLINTBEGIN(bugprone-branch-clone)
  if (isa<AIEX::CertLocalBarrierOp>(o)) {
    text_cost += 4; // ISA_OPSIZE_LOCAL_BARRIER
  } else if (isa<AIEX::CertRemoteBarrierOp>(o)) {
    text_cost += 8; // ISA_OPSIZE_REMOTE_BARRIER
  } else if (isa<AIEX::CertRelAcqSyncOp>(o)) {
    text_cost += 12; // encoded REL_ACQ_SYNC instruction size
  } else if (isa<AIEX::CertWaitTCTSOp>(o)) {
    text_cost += 8; // wait tct
  } else if (isa<AIEX::CertMaskWrite32Op, AIEX::CertMaskPoll32Op>(o)) {
    text_cost += 16; // mask write / poll
  } else if (isa<AIEX::CertWrite32Op>(o)) {
    text_cost += 12; // ISA_OPSIZE_WRITE_32
  } else if (isa<AIEX::CertApplyOffset57Op>(o)) {
    text_cost += 8; // ISA_OPSIZE_APPLY_OFFSET_57
  } else if (isa<AIEX::CertNopOp>(o)) {
    text_cost += 4; // ISA_OPSIZE_NOP
  } else if (isa<AIEX::CertPreemptOp>(o)) {
    text_cost += 8; // ISA_OPSIZE_PREEMPT
  } else if (isa<AIEX::CertLoadPdiOp>(o)) {
    text_cost += 12; // ISA_OPSIZE_LOAD_PDI
    // NOLINTEND(bugprone-branch-clone)
  } else if (auto syncOp = dyn_cast<AIEX::CertUcDmaWriteDesSyncOp>(o)) {
    // The merge keeps only the last enqueue of a run, so the others are free.
    if (!seen.useCounts ||
        !findMergeablePrevious(syncOp, symbolTable, *seen.useCounts))
      text_cost += 4; // ISA_OPSIZE_UC_DMA_WRITE_DES_SYNC
    addChainDataCost(syncOp.getSymbol(), symbolTable, data_cost, seen);
  } else if (auto desOp = dyn_cast<AIEX::CertUcDmaWriteDesOp>(o)) {
    text_cost += 8; // ISA_OPSIZE_UC_DMA_WRITE_DES
    addChainDataCost(desOp.getSymbol(), symbolTable, data_cost, seen);
  } else if (isa<AIEX::CertWaitUcDmaOp>(o)) {
    text_cost += 4; // ISA_OPSIZE_WAIT_UC_DMA
  } else if (isa<AIEX::CertRead32Op>(o)) {
    text_cost += 8; // ISA_OPSIZE_READ_32
  } else if (isa<AIEX::CertRead32DOp>(o)) {
    text_cost += 4; // ISA_OPSIZE_READ_32_D
  } else if (isa<AIEX::CertWrite32DOp>(o)) {
    text_cost += 12; // ISA_OPSIZE_WRITE_32_D
  } else if (isa<AIEX::CertSaveTimestampsOp>(o)) {
    text_cost += 8; // ISA_OPSIZE_SAVE_TIMESTAMPS
  } else if (isa<AIEX::CertSaveRegisterOp>(o)) {
    text_cost += 12; // ISA_OPSIZE_SAVE_REGISTER
  }
}

static uint32_t
estimateCost(AIEX::CertPageOp op, const SymbolTable &symbolTable,
             const llvm::DenseMap<StringAttr, unsigned> *useCounts,
             uint32_t split_target, AIEX::CertJobOp &split_job,
             Block::iterator &split_iter, bool &found_split_point) {
  uint32_t text_cost = 32; // page header: `.align 16` padding plus `.eop`
  uint32_t data_cost = 0;
  PageDataSeen seen;
  seen.useCounts = useCounts;
  found_split_point = false;

  for (auto job : op.getBody().front().getOps<AIEX::CertJobOp>()) {
    // Cuts inside a job that uses local registers would lose their values.
    bool splittable = !jobUsesLocalRegister(job);
    // START_JOB precedes the body, so it is already spent at every candidate
    // split point inside this job; END_JOB is charged after the body below.
    text_cost += cert_job_start_cost;
    for (auto &o : job.getBody().front().getOperations()) {
      Block::iterator current(&o);
      if (splittable && !found_split_point && !isa<AIE::EndOp>(o) &&
          current != job.getBody().front().begin() &&
          (text_cost + data_cost) >= split_target) {
        split_job = job;
        split_iter = current;
        found_split_point = true;
      }

      updateCostForOp(o, symbolTable, text_cost, data_cost, seen);

      if (splittable && !found_split_point &&
          (text_cost + data_cost) >= split_target) {
        Block::iterator next = current;
        ++next;
        if (next != job.getBody().front().end() && !isa<AIE::EndOp>(*next)) {
          split_job = job;
          split_iter = next;
          found_split_point = true;
        } else if (!isa<AIE::EndOp>(o) &&
                   current != job.getBody().front().begin()) {
          // Cutting after the last real op would leave an empty second half.
          // Cut before it; exclude the terminator to guarantee progress.
          split_job = job;
          split_iter = current;
          found_split_point = true;
        }
      }
    }
    text_cost += cert_job_end_cost;
  }
  return text_cost + data_cost;
}

// A cut before flat index p separates a span [lo, hi] when lo < p <= hi.
// Local barrier participants must share a page (see
// checkLocalBarrierColocation). A payload patch must share a page with every
// later uC-DMA push of that payload: each page carries its own payload copy,
// so a push on another page would use the unpatched addresses.
enum class SpanKind { LocalBarrier, PatchedPayload };

struct IndivisibleSpan {
  int lo, hi;
  SpanKind kind;
};

// Index non-terminator ops in textual order and record indivisible spans.
static void computeIndivisibleSpans(AIEX::CertPageOp page,
                                    const SymbolTable &symbolTable,
                                    std::map<Operation *, int> &flatIndex,
                                    SmallVectorImpl<IndivisibleSpan> &spans) {
  std::map<int, std::pair<int, int>> barriers;
  // Patches accumulate and survive pushes, so later pushes depend on the
  // earliest patch of their payload.
  llvm::StringMap<int> firstPatch;
  auto payloadsOf = [&](StringRef chainSym) {
    SmallVector<StringRef> payloads;
    auto chain = symbolTable.lookup<AIEX::CertUcDmaChainOp>(chainSym);
    if (!chain || chain.getBody().empty())
      return payloads;
    for (auto bd : chain.getBody().front().getOps<AIEX::CertUcDmaBdOp>())
      payloads.push_back(bd.getRemoteAddress());
    return payloads;
  };

  int idx = 0;
  for (auto job : page.getBody().front().getOps<AIEX::CertJobOp>()) {
    for (auto &o : job.getBody().front().getOperations()) {
      if (isa<AIE::EndOp>(o))
        continue;
      flatIndex[&o] = idx;
      if (auto bar = dyn_cast<AIEX::CertLocalBarrierOp>(o)) {
        int id = static_cast<int>(bar.getLocalBarrierId());
        auto it = barriers.find(id);
        if (it == barriers.end())
          barriers[id] = {idx, idx};
        else {
          it->second.first = std::min(it->second.first, idx);
          it->second.second = std::max(it->second.second, idx);
        }
      } else if (auto patch = dyn_cast<AIEX::CertApplyOffset57Op>(o)) {
        firstPatch.try_emplace(patch.getSymbol(), idx);
      } else if (StringRef pushed = pushedChain(o); !pushed.empty()) {
        for (StringRef payload : payloadsOf(pushed)) {
          auto it = firstPatch.find(payload);
          if (it != firstPatch.end())
            spans.push_back({it->second, idx, SpanKind::PatchedPayload});
        }
      }
      ++idx;
    }
  }
  for (auto &[id, span] : barriers)
    spans.push_back({span.first, span.second, SpanKind::LocalBarrier});
}

// Return whether the cut separates a span, optionally reporting its kind.
static bool cutSeparatesSpan(ArrayRef<IndivisibleSpan> spans, int p,
                             SpanKind *kind = nullptr) {
  const auto *it = llvm::find_if(
      spans, [p](const IndivisibleSpan &s) { return s.lo < p && s.hi >= p; });
  if (it == spans.end())
    return false;
  if (kind)
    *kind = it->kind;
  return true;
}

// Choose the span-safe cut closest to split_target, allowing both interior
// and job-boundary cuts. Each half needs content so repeated splitting
// progresses. With `fill`, choose instead the cut that fills the earlier page
// most without exceeding split_target, else the one that exceeds it least.
static bool
findLegalSplitPoint(AIEX::CertPageOp page, const SymbolTable &symbolTable,
                    const llvm::DenseMap<StringAttr, unsigned> *useCounts,
                    uint32_t split_target,
                    const std::map<Operation *, int> &flatIndex,
                    ArrayRef<IndivisibleSpan> spans, AIEX::CertJobOp &split_job,
                    Block::iterator &split_iter, bool fill = false) {
  uint32_t text_cost = 32; // page header, mirrors estimateCost
  uint32_t data_cost = 0;
  PageDataSeen seen; // mirrors estimateCost
  seen.useCounts = useCounts;
  bool found = false;
  uint32_t best_delta = 0;
  bool best_fits = false;
  uint32_t best_cost = 0;
  // Whether some job already visited holds a real op, i.e. whether cutting at
  // the current job's first op would leave content on the earlier page.
  bool sawOpInEarlierJob = false;
  for (auto job : page.getBody().front().getOps<AIEX::CertJobOp>()) {
    text_cost += cert_job_start_cost;             // mirrors estimateCost
    bool splittable = !jobUsesLocalRegister(job); // mirrors estimateCost
    bool sawOpInJob = false;
    for (auto &o : job.getBody().front().getOperations()) {
      if (isa<AIE::EndOp>(o))
        continue;
      Block::iterator current(&o);
      // Candidate: cut before `o`, legal as an interior cut when an op of this
      // job precedes it, or as a job-boundary cut when an earlier job does.
      // Admitting the latter matters for a page built of small jobs whose sizes
      // only sum over the limit: no job has an interior point worth cutting at,
      // yet a cut between two whole jobs splits it perfectly well.
      if (sawOpInJob ? splittable : sawOpInEarlierJob) {
        auto fi = flatIndex.find(&o);
        int p = fi == flatIndex.end() ? 0 : fi->second;
        if (!cutSeparatesSpan(spans, p)) {
          uint32_t cost = text_cost + data_cost;
          uint32_t delta =
              cost > split_target ? cost - split_target : split_target - cost;
          // Filling compares what the earlier page will cost: an interior cut
          // ends it with this job's END_JOB, and a job-boundary cut leaves
          // this job's START_JOB to the later page.
          uint32_t pageCost = sawOpInJob ? cost + cert_job_end_cost
                                         : cost - cert_job_start_cost;
          bool fits = pageCost <= split_target;
          bool better = fill ? (fits && (!best_fits || pageCost > best_cost)) ||
                                   (!fits && !best_fits && pageCost < best_cost)
                             : delta < best_delta;
          if (!found || better) {
            found = true;
            best_delta = delta;
            best_fits = fits;
            best_cost = pageCost;
            split_job = job;
            split_iter = current;
          }
        }
      }
      updateCostForOp(o, symbolTable, text_cost, data_cost, seen);
      sawOpInJob = true;
    }
    text_cost += cert_job_end_cost; // mirrors estimateCost
    sawOpInEarlierJob |= sawOpInJob;
  }
  return found;
}

namespace {

// Pattern to isolate load_pdi and preempt operations into their own job and
// page According to CERT spec: "load_pdi and preempt should take one whole job
// which in turn should take one whole page"
struct IsolateFullPageOpsPattern : OpRewritePattern<AIEX::CertJobOp> {
  // `hadError` is raised with an error diagnostic, as in
  // SplitCertPageOpPattern.
  IsolateFullPageOpsPattern(MLIRContext *context, bool *hadError)
      : OpRewritePattern(context), hadError(hadError) {}

  // Create an empty, terminated cert.page directly after `after`, in the same
  // block. Staying in `after`'s block is what keeps a page that was moved into
  // a cert.attach_to_group by placement lowering on its uC.
  static AIEX::CertPageOp makePageAfter(PatternRewriter &rewriter,
                                        Operation *after, Location loc) {
    rewriter.setInsertionPointAfter(after);
    auto page = AIEX::CertPageOp::create(rewriter, loc);
    page.getBody().push_back(new Block());
    AIEX::CertPageOp::ensureTerminator(page.getBody(), rewriter, loc);
    return page;
  }

  LogicalResult matchAndRewrite(AIEX::CertJobOp jobOp,
                                PatternRewriter &rewriter) const override {

    // Find first load_pdi or preempt in this job
    Operation *fullPageOp = nullptr;
    Block::iterator fullPageOpIter;
    for (Block::iterator it = jobOp.getBody().front().begin();
         it != jobOp.getBody().front().end(); ++it) {
      if (isa<AIEX::CertLoadPdiOp, AIEX::CertPreemptOp>(*it)) {
        fullPageOp = &*it;
        fullPageOpIter = it;
        break;
      }
    }

    if (!fullPageOp)
      return failure(); // No full-page op in this job

    auto parentPage = jobOp->getParentOfType<AIEX::CertPageOp>();
    if (!parentPage)
      return failure(); // No parent page (unusual but skip)

    // Real ops in this job (the terminator does not count).
    size_t opCount = 0;
    for (Operation &op : jobOp.getBody().front().getOperations())
      if (!isa<AIE::EndOp>(op))
        opCount++;

    // Pages execute in order, so the rewrite has to preserve this job's
    // position among its *siblings*, not just relative to the parent page:
    // anchoring every new page on the parent page's boundary hoists the jobs
    // that surround this one across the isolated load_pdi/preempt. Nothing
    // downstream checks op order, so that reordering is silent.
    SmallVector<Operation *> leadingSiblings, trailingSiblings;
    bool pastSelf = false;
    for (Operation &op : parentPage.getBody().front()) {
      if (isa<AIE::EndOp>(op))
        continue;
      if (&op == jobOp.getOperation()) {
        pastSelf = true;
        continue;
      }
      (pastSelf ? trailingSiblings : leadingSiblings).push_back(&op);
    }

    // Already properly isolated: sole op of the sole job of its page.
    if (opCount == 1 && leadingSiblings.empty() && trailingSiblings.empty())
      return failure();

    auto loc = jobOp.getLoc();

    // The parent page stays where it is and keeps the leading siblings; every
    // page created below is chained after it, in program order.
    Operation *anchor = parentPage.getOperation();

    if (opCount == 1) {
      // The job is exactly the full-page op: it just needs a page of its own.
      auto isolatedPage = makePageAfter(rewriter, anchor, loc);
      jobOp->moveBefore(isolatedPage.getBody().front().getTerminator());
      anchor = isolatedPage;
    } else {
      // Mixed job: split it into up to three jobs, each on its own page, in
      // source order (ops before the full-page op, it, then the ops after).
      auto parentDevice = jobOp->getParentOfType<AIE::DeviceOp>();
      uint32_t maxJobId = 0;
      parentDevice.walk([&](AIEX::CertJobOp certJobOp) {
        maxJobId = std::max(maxJobId, certJobOp.getJobId());
      });
      uint32_t beforeJobId = jobOp.getJobId();
      uint32_t fullPageJobId = maxJobId + 1;
      uint32_t afterJobId = maxJobId + 2;

      SmallVector<Operation *> beforeOps, afterOps;
      for (Block::iterator it = jobOp.getBody().front().begin();
           it != fullPageOpIter; ++it)
        if (!isa<AIE::EndOp>(*it))
          beforeOps.push_back(&*it);
      Block::iterator afterStart = std::next(fullPageOpIter);
      for (Block::iterator it = afterStart; it != jobOp.getBody().front().end();
           ++it)
        if (!isa<AIE::EndOp>(*it))
          afterOps.push_back(&*it);

      // Isolation is mandatory, so a local register written before the
      // full-page op and read after it cannot be kept; reject the job.
      if (auto crossing = findLocalRegisterCrossingIn(afterOps)) {
        StringRef name = fullPageOp->getName().getStringRef();
        *hadError = true;
        return jobOp.emitError()
               << "job " << jobOp.getJobId() << " must be split around its "
               << name << ", but local register r" << *crossing
               << " is written before it and read after it; keep that "
                  "register's uses on one side of the "
               << name << ", or put them in a separate job";
      }

      auto emitJobPage = [&](uint32_t jobId, ArrayRef<Operation *> ops) {
        auto page = makePageAfter(rewriter, anchor, loc);
        rewriter.setInsertionPoint(page.getBody().front().getTerminator());
        auto job = AIEX::CertJobOp::create(rewriter, loc, jobId);
        job.getBody().push_back(new Block());
        AIEX::CertJobOp::ensureTerminator(job.getBody(), rewriter, loc);
        for (Operation *op : ops)
          op->moveBefore(job.getBody().front().getTerminator());
        anchor = page;
      };

      if (!beforeOps.empty())
        emitJobPage(beforeJobId, beforeOps);
      emitJobPage(fullPageJobId, {fullPageOp});
      if (!afterOps.empty())
        emitJobPage(afterJobId, afterOps);

      rewriter.eraseOp(jobOp);
    }

    // The trailing siblings cannot stay on the parent page, which now precedes
    // the isolated page, so they move to a page of their own behind it.
    if (!trailingSiblings.empty()) {
      auto tailPage = makePageAfter(rewriter, anchor, loc);
      for (Operation *op : trailingSiblings)
        op->moveBefore(tailPage.getBody().front().getTerminator());
    }

    if (llvm::all_of(parentPage.getBody().front(),
                     [](Operation &op) { return isa<AIE::EndOp>(op); }))
      rewriter.eraseOp(parentPage);

    return success();
  }

  bool *hadError;
};

struct SplitCertPageOpPattern : OpRewritePattern<AIEX::CertPageOp> {
  // `hadError` is raised when the pattern emits an error diagnostic. A rewrite
  // pattern returning failure() is ordinary control flow -- it does NOT fail
  // the pass -- so without this the "cannot split" error below would print and
  // the oversized page would still reach codegen. The pass checks the flag
  // after applyPatternsGreedily and calls signalPassFailure().
  // symbolTable is the device's; splitting only clones jobs, so it stays
  // current.
  SplitCertPageOpPattern(MLIRContext *context, const SymbolTable &symbolTable,
                         const llvm::DenseMap<StringAttr, unsigned> &useCounts,
                         bool *hadError, bool fillPages)
      : OpRewritePattern(context), symbolTable(symbolTable),
        useCounts(useCounts), hadError(hadError), fill(fillPages) {}

  LogicalResult matchAndRewrite(AIEX::CertPageOp op,
                                PatternRewriter &rewriter) const override {

    constexpr uint32_t split_threshold = cert_page_size;

    AIEX::CertJobOp split_job;
    Block::iterator split_iter;
    bool found_split_point = false;
    // A page is split once its cost reaches split_threshold, so a filled
    // page has to stay below it.
    uint32_t split_target = fill ? split_threshold - 1 : cert_page_size / 2;
    // On AIE4, price enqueues as they will be after merging.
    const llvm::DenseMap<StringAttr, unsigned> *mergeCounts =
        isa<AIE::AIE4TargetModel>(
            op->getParentOfType<AIE::DeviceOp>().getTargetModel())
            ? &useCounts
            : nullptr;
    uint32_t cost = estimateCost(op, symbolTable, mergeCounts, split_target,
                                 split_job, split_iter, found_split_point);
    LLVM_DEBUG(llvm::outs()
               << "Estimate cost for page: " << " is " << cost << "\n");

    if (cost < split_threshold)
      return failure();

    bool isImplicit = op->hasAttr("cert.implicit");

    std::map<Operation *, int> flatIndex;
    SmallVector<IndivisibleSpan> spans;
    computeIndivisibleSpans(op, symbolTable, flatIndex, spans);

    // The initial estimate can miss a job-boundary cut or an earlier candidate;
    // search all positions before declaring the page unsplittable (always,
    // when filling). Spans are not applied here: a page whose cuts are all
    // blocked by a span has split points, and the span check below reports
    // which constraint blocks them.
    if (fill || !found_split_point)
      found_split_point =
          findLegalSplitPoint(op, symbolTable, mergeCounts, split_target,
                              flatIndex, {}, split_job, split_iter, fill);

    // Over the split trigger but with nowhere to cut. Every cut has to leave at
    // least one op on each side, so a page whose bulk sits in a single one-op
    // job offers none. Leave the page alone -- but if it is also over the hard
    // limit, it will not load, so say so instead of emitting a page the
    // firmware will reject.
    if (!found_split_point) {
      if (cost > cert_page_limit) {
        auto jobs = op.getBody().front().getOps<AIEX::CertJobOp>();
        auto blocker = llvm::find_if(jobs, jobUsesLocalRegister);
        if (blocker != jobs.end())
          op.emitError() << "cert.page is an estimated " << cost
                         << " bytes, over the " << cert_page_limit
                         << "-byte microcontroller page limit, and cannot be "
                            "split: job "
                         << (*blocker).getJobId()
                         << " uses local registers r0..r7, which do not "
                            "survive a split; break it into smaller jobs "
                            "that each keep a register's definition and "
                            "uses together";
        else
          op.emitError() << "cert.page is an estimated " << cost
                         << " bytes, over the " << cert_page_limit
                         << "-byte microcontroller page limit, and offers no "
                            "split point (a split must leave at least one op "
                            "on each page); break the oversized job into "
                            "smaller jobs";
        *hadError = true;
      }
      return failure();
    }

    // Never split a local_barrier participant set, or a payload patch from a
    // later push of that payload, across an .eop. If the cost-chosen split
    // point would, retarget to a legal split point; if none exists the page
    // cannot be made legal, so fail the compile rather than emit something
    // broken. An implicit page (formed by formImplicitPages) groups jobs meant
    // to be cooperatively scheduled together; an explicit page is a
    // user-authored boundary. This governs the wording of the diagnostics
    // below (the remedy differs), not whether they fire.
    if (!spans.empty()) {
      auto fi = flatIndex.find(&*split_iter);
      int p = fi == flatIndex.end() ? 0 : fi->second;
      SpanKind kind = SpanKind::LocalBarrier;
      if (cutSeparatesSpan(spans, p, &kind)) {
        if (!findLegalSplitPoint(op, symbolTable, mergeCounts, split_target,
                                 flatIndex, spans, split_job, split_iter,
                                 fill)) {
          // Leave the page whole: a severed span hangs the firmware or pushes
          // stale addresses, so an oversized page is the better of the two.
          // That is only survivable while the page still fits; past
          // cert_page_limit, diagnose and raise `hadError` so the pass fails
          // rather than only this rewrite.
          if (cost > cert_page_limit) {
            bool barrier = kind == SpanKind::LocalBarrier;
            StringRef what = barrier
                                 ? "a local_barrier participant set"
                                 : "a cert.apply_offset_57 from a uC-DMA push "
                                   "of the payload it patches";
            if (isImplicit)
              op.emitError()
                  << "implicit cert.page is an estimated " << cost
                  << " bytes, over the " << cert_page_limit
                  << "-byte microcontroller page limit, and cannot be split "
                     "without separating "
                  << what
                  << " across pages; insert an explicit cert.page boundary to "
                  << (barrier ? "co-locate the barrier participants"
                              : "co-locate each apply_offset_57 with its "
                                "pushes");
            else
              op.emitError()
                  << "cert.page is an estimated " << cost << " bytes, over the "
                  << cert_page_limit
                  << "-byte microcontroller page limit, and cannot be split "
                     "without separating "
                  << what << " across pages; reduce the page's contents or "
                  << (barrier ? "regroup its local_barrier participants"
                              : "regroup its apply_offset_57 ops and their "
                                "pushes")
                  << " so that a legal split point exists";
            *hadError = true;
          }
          return failure();
        }
      }
    }

    // splitting an implicit page turns jobs that were meant to run
    // cooperatively on one page into strictly sequential pages. Warn so the
    // user can insert an explicit boundary if the serialization is unintended.
    if (isImplicit)
      op.emitRemark()
          << "auto-split of implicit cert.page serializes cooperatively-"
             "scheduled jobs into separate sequential pages; insert an "
             "explicit "
             "cert.page boundary to control where the split occurs";

    auto loc = op.getLoc();

    // Preserve source order across both pages so cross-page dependencies stay
    // backward. A job-boundary cut moves split_job whole onto the later page.
    bool jobBoundaryCut = split_iter == split_job.getBody().front().begin();
    auto earlierJobHasRealOp = [&]() {
      for (auto job : op.getBody().front().getOps<AIEX::CertJobOp>()) {
        if (job == split_job)
          break;
        for (auto &o : job.getBody().front().getOperations())
          if (!isa<AIE::EndOp>(o))
            return true;
      }
      return false;
    };
    if (jobBoundaryCut && !earlierJobHasRealOp())
      llvm::reportFatalInternalError(
          "a job-boundary cut needs a preceding job with content, else the "
          "earlier page is empty and the split makes no progress");

    // The second half of a split job takes the next ID, which may collide
    // with another job on its page; allocateJobIds resolves that after all
    // splitting is done.
    auto cloneJobRange = [&](AIEX::CertJobOp sourceJob, uint32_t jobId,
                             Block::iterator begin, Block::iterator end) {
      auto newJobOp = AIEX::CertJobOp::create(rewriter, loc, jobId);
      Block *newJobBlock = new Block();
      newJobOp.getBody().push_back(newJobBlock);

      IRMapping mapper;
      Block &sourceBlock = sourceJob.getBody().front();
      for (BlockArgument arg : sourceBlock.getArguments()) {
        BlockArgument newArg =
            newJobBlock->addArgument(arg.getType(), arg.getLoc());
        mapper.map(arg, newArg);
      }

      rewriter.setInsertionPointToStart(newJobBlock);
      for (Block::iterator oi = begin; oi != end; ++oi) {
        if (!isa<AIE::EndOp>(*oi))
          rewriter.clone(*oi, mapper);
      }
      AIEX::CertJobOp::ensureTerminator(newJobOp.getBody(), rewriter, loc);
    };

    rewriter.setInsertionPoint(op);
    auto newPageOp0 = AIEX::CertPageOp::create(rewriter, loc);
    Block *newPageBlock0 = new Block();
    newPageOp0.getBody().push_back(newPageBlock0);

    auto newPageOp1 = AIEX::CertPageOp::create(rewriter, loc);
    Block *newPageBlock1 = new Block();
    newPageOp1.getBody().push_back(newPageBlock1);

    // propagate the implicit tag so a later re-split of either fragment
    // still knows it came from an implicit page and diagnoses consistently.
    if (isImplicit) {
      newPageOp0->setAttr("cert.implicit", rewriter.getUnitAttr());
      newPageOp1->setAttr("cert.implicit", rewriter.getUnitAttr());
    }

    for (auto job : op.getBody().front().getOps<AIEX::CertJobOp>()) {
      if (job == split_job) {
        if (jobBoundaryCut) {
          // Whole job to the later page: partitioning it at its own first op
          // would leave an empty half behind on the earlier page.
          rewriter.setInsertionPointToEnd(newPageBlock1);
          cloneJobRange(job, job.getJobId(), job.getBody().front().begin(),
                        job.getBody().front().end());
          continue;
        }
        rewriter.setInsertionPointToEnd(newPageBlock0);
        cloneJobRange(job, job.getJobId(), job.getBody().front().begin(),
                      split_iter);

        rewriter.setInsertionPointToEnd(newPageBlock1);
        cloneJobRange(job, job.getJobId() + 1, split_iter,
                      job.getBody().front().end());
        continue;
      }

      if (job->isBeforeInBlock(split_job)) {
        rewriter.setInsertionPointToEnd(newPageBlock0);
        cloneJobRange(job, job.getJobId(), job.getBody().front().begin(),
                      job.getBody().front().end());
      } else {
        rewriter.setInsertionPointToEnd(newPageBlock1);
        cloneJobRange(job, job.getJobId(), job.getBody().front().begin(),
                      job.getBody().front().end());
      }
    }

    AIEX::CertPageOp::ensureTerminator(newPageOp0.getBody(), rewriter, loc);
    AIEX::CertPageOp::ensureTerminator(newPageOp1.getBody(), rewriter, loc);

    rewriter.eraseOp(op);
    return success();
  }

  const SymbolTable &symbolTable;
  const llvm::DenseMap<StringAttr, unsigned> &useCounts;
  bool *hadError;
  bool fill;
};

// Explicit group 0 shares the default stream. Flatten it before page formation
// so it does not introduce an artificial scheduling boundary.
static void inlineDefaultGroup(AIE::DeviceOp dev) {
  Block *body = dev.getBody();
  SmallVector<AIEX::CertAttachToGroupOp> zeroGroups;
  for (auto grp : body->getOps<AIEX::CertAttachToGroupOp>())
    if (grp.getGroupId() == 0)
      zeroGroups.push_back(grp);
  for (auto grp : zeroGroups) {
    SmallVector<Operation *> inner;
    for (Operation &op : grp.getBody().front())
      if (!isa<AIE::EndOp>(op))
        inner.push_back(&op);
    for (Operation *op : inner)
      op->moveBefore(grp.getOperation());
    grp.erase();
  }
}

// Group a block's maximal runs of contiguous top-level cert.job ops into
// implicit cert.page ops (only an explicit cert.page delimits; the
// {cert.configure} job stays isolated in its own page). Applied per uC stream.
static void formImplicitPagesInBlock(Block *body, OpBuilder &builder) {
  // Snapshot top-level ops; the body is mutated while iterating.
  SmallVector<Operation *> topOps;
  for (Operation &op : *body)
    topOps.push_back(&op);

  // `cert.implicit` marks a page formed from a run of *user* jobs -- a
  // boundary the author could have drawn but didn't. The splitter's diagnostics
  // are keyed off it and all advise editing page boundaries, so it must not be
  // set on a page the user cannot restructure. The compiler-synthesized
  // @configure page is exactly that case, and it is isolated by construction,
  // so the tag would buy nothing there anyway.
  auto openPage = [&](Location loc, Operation *before,
                      bool implicit) -> AIEX::CertPageOp {
    builder.setInsertionPoint(before);
    auto page = AIEX::CertPageOp::create(builder, loc);
    if (implicit)
      page->setAttr("cert.implicit", builder.getUnitAttr());
    Block *b = new Block();
    page.getBody().push_back(b);
    AIEX::CertPageOp::ensureTerminator(page.getBody(), builder, loc);
    return page;
  };

  // The (tile, channel) actors a job wait_tcts on, keyed exactly as
  // AIECertVerify's G-tct check (checkWaitTctsUniqueness) keys them so the two
  // stay consistent.
  auto waitTctsActors = [](AIEX::CertJobOp job) {
    std::set<std::pair<int, int>> actors;
    job.walk([&](AIEX::CertWaitTCTSOp wait) {
      actors.insert({wait.getTileId(), wait.getChannelId()});
    });
    return actors;
  };

  AIEX::CertPageOp currentPage; // null => no open implicit page
  // Actors already waited on by the jobs accumulated into `currentPage`.
  std::set<std::pair<int, int>> pageActors;
  auto closePage = [&]() {
    currentPage = nullptr;
    pageActors.clear();
  };

  for (Operation *op : topOps) {
    if (auto job = dyn_cast<AIEX::CertJobOp>(op)) {
      if (job->hasAttr("cert.configure")) {
        // Keep the configuration job isolated in its own page. Not tagged
        // implicit: the user did not author this job and cannot add a boundary
        // inside it, so the auto-split remark would be noise on every compile
        // whose
        // config transaction is large enough to split (and it usually is).
        auto page = openPage(job.getLoc(), job, /*implicit=*/false);
        job->moveBefore(page.getBody().front().getTerminator());
        closePage();
        continue;
      }
      // G-tct: at most one job per page may wait on a given actor. Two jobs
      // that each legally wait on the same (tile, channel) -- an ordinary shape
      // for two runtime sequences sharing a shim channel -- are only legal
      // while they sit on separate pages, so grouping them would manufacture a
      // verifier error out of valid input. Cut a page boundary instead, exactly
      // as an over-size job would.
      auto actors = waitTctsActors(job);
      if (currentPage &&
          llvm::any_of(actors, [&](const std::pair<int, int> &actor) {
            return pageActors.count(actor);
          }))
        closePage();
      if (!currentPage)
        currentPage = openPage(job.getLoc(), job, /*implicit=*/true);
      job->moveBefore(currentPage.getBody().front().getTerminator());
      pageActors.insert(actors.begin(), actors.end());
    } else if (isa<AIEX::CertPageOp>(op)) {
      // An explicit page delimits the current implicit run.
      closePage();
    }
    // All other ops (structural / control containers) do not delimit a run.
  }
}

static void formImplicitPages(AIE::DeviceOp dev) {
  OpBuilder builder(dev.getContext());
  formImplicitPagesInBlock(dev.getBody(), builder);
  // Each other uC (attach_to_group) forms implicit pages within its own stream,
  // so adjacent jobs on that uC are cooperatively co-located too.
  SmallVector<AIEX::CertAttachToGroupOp> groups;
  for (auto grp : dev.getBody()->getOps<AIEX::CertAttachToGroupOp>())
    groups.push_back(grp);
  for (auto grp : groups)
    formImplicitPagesInBlock(&grp.getBody().front(), builder);
}

// Force the implicit configuration page to be the first page on uC0:
// @configure sets up the device (DMA/lock/core config), so it must strictly
// precede all other uC0 pages regardless of where it appeared textually. The
// config job is already isolated in its own page by formImplicitPages; here we
// just hoist that page to the front of the device body (structural ops are not
// control code, so position relative to them does not matter).
static void moveConfigPageFirst(AIE::DeviceOp dev) {
  Block *body = dev.getBody();
  AIEX::CertPageOp configPage;
  for (auto page : body->getOps<AIEX::CertPageOp>()) {
    for (auto job : page.getBody().front().getOps<AIEX::CertJobOp>()) {
      if (job->hasAttr("cert.configure")) {
        configPage = page;
        break;
      }
    }
    if (configPage)
      break;
  }
  if (configPage && &body->front() != configPage.getOperation())
    configPage->moveBefore(&body->front());
}

// Move nonzero placements into their controller containers, retaining order.
static void lowerPagePlacementToGroups(AIE::DeviceOp dev) {
  Block *body = dev.getBody();

  // Collect placed top-level pages by resolved group id, in first-seen order.
  std::map<int32_t, SmallVector<AIEX::CertPageOp, 4>> byGroup;
  for (auto page : body->getOps<AIEX::CertPageOp>()) {
    if (auto placement = page.getPlacementAttr()) {
      auto gid = static_cast<int32_t>(placement.getInt());
      if (gid != 0)
        byGroup[gid].push_back(page);
    }
  }

  OpBuilder builder(dev.getContext());
  for (auto &entry : byGroup) {
    int32_t gid = entry.first;
    SmallVector<AIEX::CertPageOp, 4> &pages = entry.second;

    // Create the group op where the first placed page currently lives (avoids
    // assuming anything about a device terminator).
    builder.setInsertionPoint(pages.front());
    auto grp = AIEX::CertAttachToGroupOp::create(builder, dev.getLoc(), gid);
    Block *grpBlock = new Block();
    grp.getBody().push_back(grpBlock);

    // Move the placed pages into the group, in order, dropping the
    // now-redundant placement attribute (the group encodes it).
    for (AIEX::CertPageOp page : pages) {
      page->removeAttr("placement");
      page->moveBefore(grpBlock, grpBlock->end());
    }
    AIEX::CertAttachToGroupOp::ensureTerminator(grp.getBody(), builder,
                                                dev.getLoc());
  }
}

// The firmware indexes job contexts by job_id % 64, and a page's jobs finish
// before the next page starts. Keep each page's noncolliding IDs and move the
// colliding ones to free slots.
static LogicalResult allocateJobIds(AIE::DeviceOp device) {
  WalkResult result = device.walk([&](AIEX::CertPageOp page) {
    std::bitset<AIEX::CertJobOp::NumSlots> used;
    SmallVector<AIEX::CertJobOp> collisions;
    unsigned count = 0;
    for (auto job : page.getBody().front().getOps<AIEX::CertJobOp>()) {
      unsigned slot = job.getJobId() % AIEX::CertJobOp::NumSlots;
      if (used.test(slot))
        collisions.push_back(job);
      used.set(slot);
      ++count;
    }
    if (count > AIEX::CertJobOp::NumSlots) {
      page.emitError() << "cert.page has " << count << " jobs, exceeding the "
                       << AIEX::CertJobOp::NumSlots
                       << " firmware job slots; reduce the jobs on this page";
      return WalkResult::interrupt();
    }
    unsigned slot = 0;
    for (auto job : collisions) {
      while (used.test(slot))
        ++slot;
      job.setJobId(slot);
      used.set(slot);
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

struct AIECertPagesPass
    : xilinx::AIEX::impl::AIECertPagesBase<AIECertPagesPass> {
  void runOnOperation() override {
    inlineDefaultGroup(getOperation());

    formImplicitPages(getOperation());

    // Force the @configure page to be first on uC0.
    moveConfigPageFirst(getOperation());

    // Lower cert.page placement to cert.attach_to_group BEFORE isolate
    // and split. Those rewrites create replacement pages adjacent to the
    // original (same parent block) with the no-placement builder; running the
    // placement grouping first means placed pages already live inside their
    // cert.attach_to_group, so any pages the later rewrites spawn stay in the
    // same group by position. (Doing this last silently dropped placement from
    // split/isolated pages, emitting them on group 0.)
    lowerPagePlacementToGroups(getOperation());

    // The steps below look chains and payloads up many times per op. None of
    // them creates a symbol, and the merge removes the chains it erases.
    SymbolTable symbolTable(getOperation());

    // First, isolate load_pdi and preempt operations into their own job/page
    bool isolateError = false;
    RewritePatternSet isolatePatterns(&getContext());
    isolatePatterns.insert<IsolateFullPageOpsPattern>(&getContext(),
                                                      &isolateError);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(isolatePatterns))))
      signalPassFailure();
    if (isolateError)
      return signalPassFailure();

    // Then apply the page splitting pattern. `splitError` catches diagnostics
    // the pattern emits while declining to split (see SplitCertPageOpPattern):
    // applyPatternsGreedily reports only whether the rewrite converged, so an
    // illegal-to-split page would otherwise print an error and still compile.
    //
    // Symbol use counts, shared by the splitter's pricing and the merge.
    // Splitting doesn't change them, so count once. If any symbol use is
    // unknown, the map stays empty and nothing merges.
    llvm::DenseMap<StringAttr, unsigned> useCounts;
    if (auto uses = SymbolTable::getSymbolUses(&getOperation().getRegion()))
      for (const SymbolTable::SymbolUse &use : *uses)
        ++useCounts[use.getSymbolRef().getRootReference()];
    bool splitError = false;
    RewritePatternSet p1(&getContext());
    p1.insert<SplitCertPageOpPattern>(&getContext(), symbolTable, useCounts,
                                      &splitError, fillPages);
    if (failed(applyPatternsGreedily(getOperation(), std::move(p1))))
      signalPassFailure();
    if (splitError)
      signalPassFailure();

    if (failed(allocateJobIds(getOperation())))
      return signalPassFailure();

    // Add the merge pattern for CertUcDmaWriteDesSyncOps.
    RewritePatternSet p3(&getContext());
    p3.insert<MergeConsecutiveCertUcDmaWriteDesSyncOps>(&getContext(),
                                                        symbolTable, useCounts);
    if (failed(applyPatternsGreedily(getOperation(), std::move(p3))))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<mlir::ModuleOp>> AIEX::createAIENpuToCertPass() {
  return std::make_unique<AIENpuToCertPass>();
}

std::unique_ptr<OperationPass<AIE::DeviceOp>> AIEX::createAIECertPagesPass() {
  return std::make_unique<AIECertPagesPass>();
}
