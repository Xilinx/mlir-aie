//===- AIEToConfiguration.h -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../PassDetail.h"
#include "TransactionBinary.h"

#include "aie/Conversion/AIEToConfiguration/AIEToConfiguration.h"
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/IR/ControlPacketStream.h"
#include "aie/Targets/AIERT.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

extern "C" {
#include "aie_codegen.h"
}

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace xilinx {
#define GEN_PASS_DEF_AIEANNOTATECORELOCKACQUIRES
#define GEN_PASS_DEF_CONVERTAIETOCONTROLPACKETS
#define GEN_PASS_DEF_CONVERTAIETOTRANSACTION
#include "aie/Conversion/Passes.h.inc"
} // namespace xilinx

#define DEBUG_TYPE "aie-convert-to-config"

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIE;

namespace {

constexpr size_t kTxnHeaderBytes = 16;

struct TxnPreemptHeader {
  uint8_t opcode;
  uint8_t level;
  uint16_t reserved;
};

struct TxnLoadPdiHeader {
  uint8_t opcode;
  uint8_t padding;
  uint16_t id;
  uint32_t size;
  uint64_t address;
};
} // namespace

// Parse a TXN binary blob. On success return the number of columns from the
// header and a vector of parsed operations. On failure return std::nullopt.
std::optional<int> xilinx::AIE::parseTransactionBinary(
    const std::vector<uint8_t> &data,
    std::vector<TransactionBinaryOperation> &ops) {

  if (data.size() < kTxnHeaderBytes) {
    llvm::errs() << "Transaction binary is too small for header\n";
    return std::nullopt;
  }

  uint32_t major = data[0];
  uint32_t minor = data[1];
  uint32_t num_cols = data[4];

  uint32_t num_ops, txn_size;
  std::memcpy(&num_ops, &data[8], 4);
  std::memcpy(&txn_size, &data[12], 4);

  LLVM_DEBUG(llvm::dbgs() << "Major: " << major << "\n");
  LLVM_DEBUG(llvm::dbgs() << "Minor: " << minor << "\n");
  LLVM_DEBUG(llvm::dbgs() << "DevGen: " << data[2] << "\n");
  LLVM_DEBUG(llvm::dbgs() << "NumRows: " << data[3] << "\n");
  LLVM_DEBUG(llvm::dbgs() << "NumCols: " << num_cols << "\n");
  LLVM_DEBUG(llvm::dbgs() << "NumMemTileRows: " << data[5] << "\n");
  LLVM_DEBUG(llvm::dbgs() << "NumOps: " << num_ops << "\n");
  LLVM_DEBUG(llvm::dbgs() << "TxnSize: " << txn_size << " bytes\n");

  size_t i = kTxnHeaderBytes;

  auto requireBytes = [&](size_t offset, size_t length) -> bool {
    if (offset + length > data.size()) {
      llvm::errs() << "Transaction binary truncated while parsing opcode\n";
      return false;
    }
    return true;
  };

  auto read32 = [&](size_t offset) -> uint32_t {
    uint32_t value;
    std::memcpy(&value, data.data() + offset, sizeof(uint32_t));
    return value;
  };

  // Convert opcode from uint8 to a validated opcode byte
  auto convertOpcode = [](uint8_t opc) -> std::optional<uint8_t> {
    switch (opc) {
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_WRITE):
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_BLOCKWRITE):
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_MASKWRITE):
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_MASKPOLL):
    case 0x6: // XAie_TxnOpcode::XAIE_IO_PREEMPT
    case 0x8: // XAie_TxnOpcode::XAIE_IO_LOAD_PDI
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_TCT):
    case static_cast<uint8_t>(XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_DDR_PATCH):
      return opc;
    default:
      llvm::errs() << "Unhandled opcode: " << std::to_string(opc) << "\n";
      return std::nullopt;
    }
  };

  // Parse the binary blob. There are two versions supported, 0.1 and 1.0.
  // For both versions, build a list of TransactionBinaryOperation objects
  // representing the parsed operations.
  if (major == 0 && minor == 1) {
    while (i < data.size()) {
      auto maybeOpcode = convertOpcode(data[i]);
      if (!maybeOpcode)
        return std::nullopt;
      XAie_TxnOpcode opcode = static_cast<XAie_TxnOpcode>(*maybeOpcode);
      LLVM_DEBUG(llvm::dbgs() << "opcode: " + std::to_string(opcode) << "\n");

      TransactionBinaryOperation op;
      op.cmd.Opcode = opcode;

      switch (opcode) {
      case XAie_TxnOpcode::XAIE_IO_WRITE: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: WRITE (0x00)\n");
        if (!requireBytes(i, 24))
          return std::nullopt;
        uint32_t addrLo = read32(i + 8);
        uint32_t addrHi = read32(i + 12);
        uint32_t value = read32(i + 16);
        uint32_t opSize = read32(i + 20);
        if (!requireBytes(i, opSize))
          return std::nullopt;
        uint64_t addr = (static_cast<uint64_t>(addrHi) << 32) | addrLo;
        op.cmd.RegOff = addr;
        op.cmd.Value = value;
        op.cmd.Size = 0;
        i += opSize;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_BLOCKWRITE: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: BLOCKWRITE (0x01)\n");
        if (!requireBytes(i, 16))
          return std::nullopt;
        uint32_t addr = read32(i + 8);
        uint32_t opSize = read32(i + 12);
        if (opSize < 16 || !requireBytes(i, opSize))
          return std::nullopt;
        const uint8_t *payload = data.data() + i + 16;
        uint32_t payloadBytes = opSize - 16;
        op.cmd.RegOff = addr;
        op.cmd.DataPtr = reinterpret_cast<uint64_t>(payload);
        op.cmd.Size = payloadBytes;
        i += opSize;
        break;
      }
      // MASKPOLL has the same word layout as MASKWRITE (aie-codegen's
      // XAie_MaskPoll32Hdr matches XAie_MaskWrite32Hdr); the poll timeout is
      // not serialized.
      case XAie_TxnOpcode::XAIE_IO_MASKWRITE:
      case XAie_TxnOpcode::XAIE_IO_MASKPOLL: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: MASKWRITE (0x03) or MASKPOLL "
                                   "(0x04)\n");
        if (!requireBytes(i, 28))
          return std::nullopt;
        uint32_t addrLo = read32(i + 8);
        uint32_t addrHi = read32(i + 12);
        uint32_t value = read32(i + 16);
        uint32_t mask = read32(i + 20);
        uint32_t opSize = read32(i + 24);
        if (opSize < 28) {
          llvm::errs() << "Transaction op size " << opSize
                       << " is smaller than its 28-byte header\n";
          return std::nullopt;
        }
        if (!requireBytes(i, opSize))
          return std::nullopt;
        uint64_t addr = (static_cast<uint64_t>(addrHi) << 32) | addrLo;
        op.cmd.RegOff = addr;
        op.cmd.Value = value;
        op.cmd.Mask = mask;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_TCT: {
        uint32_t opSize = read32(i + 4);
        if (opSize < 16 || !requireBytes(i, opSize))
          return std::nullopt;
        uint32_t descriptor = read32(i + 8);
        uint32_t config = read32(i + 12);
        TransactionBinaryOperation::SyncPayload payload{
            /*column=*/static_cast<int32_t>((descriptor >> 16) & 0xff),
            /*row=*/static_cast<int32_t>((descriptor >> 8) & 0xff),
            /*direction=*/static_cast<int32_t>(descriptor & 0xff),
            /*channel=*/static_cast<int32_t>((config >> 24) & 0xff),
            /*columnCount=*/static_cast<int32_t>((config >> 16) & 0xff),
            /*rowCount=*/static_cast<int32_t>((config >> 8) & 0xff)};
        op.sync = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      // Not in the vendored third_party/aie-codegen enum (though the driver
      // protocol defines it); can't add it without forking upstream.
      case 0x8: { // NOLINT(clang-diagnostic-switch):
                  // XAie_TxnOpcode::XAIE_IO_LOAD_PDI
        LLVM_DEBUG(llvm::dbgs() << "opcode: LOAD_PDI (0x08)\n");
        constexpr size_t opSize = sizeof(TxnLoadPdiHeader);
        if (!requireBytes(i, opSize))
          return std::nullopt;
        TxnLoadPdiHeader header;
        std::memcpy(&header, data.data() + i, opSize);
        TransactionBinaryOperation::LoadPdiPayload payload{
            header.id, header.size, header.address};
        op.loadPdi = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_DDR_PATCH: {
        uint32_t opSize = read32(i + 4);
        if (opSize < 44 || !requireBytes(i, opSize))
          return std::nullopt;
        uint32_t action = read32(i + 20);
        uint32_t addr = read32(i + 24);
        int32_t argIdx = static_cast<int32_t>(read32(i + 32));
        uint64_t argPlus = static_cast<uint64_t>(read32(i + 40)) |
                           (static_cast<uint64_t>(read32(i + 44)) << 32);
        TransactionBinaryOperation::AddressPatchPayload payload{
            action, addr, argIdx, argPlus};
        op.addressPatch = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      case 0x6: { // XAie_TxnOpcode::XAIE_IO_PREEMPT
        LLVM_DEBUG(llvm::dbgs() << "opcode: PREEMPT (0x06)\n");
        constexpr size_t opSize = sizeof(TxnPreemptHeader);
        if (!requireBytes(i, opSize))
          return std::nullopt;
        const auto *header =
            reinterpret_cast<const TxnPreemptHeader *>(data.data() + i);
        op.cmd.Value = header->level;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      default:
        llvm::errs() << "Unhandled opcode: " << std::to_string(opcode)
                     << " for v0.1 transaction\n";
        return std::nullopt;
      }

      ops.push_back(op);
    }
  } else if (major == 1 && minor == 0) {
    while (i < data.size()) {
      auto maybeOpcode = convertOpcode(data[i]);
      if (!maybeOpcode)
        return std::nullopt;
      XAie_TxnOpcode opcode = static_cast<XAie_TxnOpcode>(*maybeOpcode);
      LLVM_DEBUG(llvm::dbgs() << "opcode: " + std::to_string(opcode) << "\n");

      TransactionBinaryOperation op;
      op.cmd.Opcode = opcode;

      switch (opcode) {
      case XAie_TxnOpcode::XAIE_IO_WRITE: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: WRITE (0x00)\n");
        if (!requireBytes(i, 12))
          return std::nullopt;
        uint32_t addr = read32(i + 4);
        uint32_t value = read32(i + 8);
        op.cmd.RegOff = addr;
        op.cmd.Value = value;
        op.cmd.Size = 0;
        i += 12;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_BLOCKWRITE: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: BLOCKWRITE (0x01)\n");
        if (!requireBytes(i, 12))
          return std::nullopt;
        uint32_t addr = read32(i + 4);
        uint32_t opSize = read32(i + 8);
        if (opSize < 12 || !requireBytes(i, opSize))
          return std::nullopt;
        const uint8_t *payload = data.data() + i + 12;
        uint32_t payloadBytes = opSize - 12;
        op.cmd.RegOff = addr;
        op.cmd.DataPtr = reinterpret_cast<uint64_t>(payload);
        op.cmd.Size = payloadBytes;
        i += opSize;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_MASKWRITE:
      case XAie_TxnOpcode::XAIE_IO_MASKPOLL: {
        LLVM_DEBUG(llvm::dbgs() << "opcode: MASKWRITE (0x03) or MASKPOLL "
                                   "(0x04)\n");
        if (!requireBytes(i, 16))
          return std::nullopt;
        uint32_t addr = read32(i + 4);
        uint32_t value = read32(i + 8);
        uint32_t mask = read32(i + 12);
        op.cmd.RegOff = addr;
        op.cmd.Value = value;
        op.cmd.Mask = mask;
        op.cmd.Size = 0;
        i += 16;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_TCT: {
        uint32_t opSize = read32(i + 4);
        if (opSize < 16 || !requireBytes(i, opSize))
          return std::nullopt;
        uint32_t descriptor = read32(i + 8);
        uint32_t config = read32(i + 12);
        TransactionBinaryOperation::SyncPayload payload{
            /*column=*/static_cast<int32_t>((descriptor >> 16) & 0xff),
            /*row=*/static_cast<int32_t>((descriptor >> 8) & 0xff),
            /*direction=*/static_cast<int32_t>(descriptor & 0xff),
            /*channel=*/static_cast<int32_t>((config >> 24) & 0xff),
            /*columnCount=*/static_cast<int32_t>((config >> 16) & 0xff),
            /*rowCount=*/static_cast<int32_t>((config >> 8) & 0xff)};
        op.sync = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      // LOAD_PDI is matched by value here too; see the first switch.
      case 0x8: { // NOLINT(clang-diagnostic-switch):
                  // XAie_TxnOpcode::XAIE_IO_LOAD_PDI
        LLVM_DEBUG(llvm::dbgs() << "opcode: LOAD_PDI (0x08)\n");
        constexpr size_t opSize = sizeof(TxnLoadPdiHeader);
        if (!requireBytes(i, opSize))
          return std::nullopt;
        TxnLoadPdiHeader header;
        std::memcpy(&header, data.data() + i, opSize);
        TransactionBinaryOperation::LoadPdiPayload payload{
            header.id, header.size, header.address};
        op.loadPdi = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      case XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_DDR_PATCH: {
        uint32_t opSize = read32(i + 4);
        if (opSize < 44 || !requireBytes(i, opSize))
          return std::nullopt;
        uint32_t action = read32(i + 20);
        uint32_t addr = read32(i + 24);
        int32_t argIdx = static_cast<int32_t>(read32(i + 32));
        uint64_t argPlus = static_cast<uint64_t>(read32(i + 40)) |
                           (static_cast<uint64_t>(read32(i + 44)) << 32);
        TransactionBinaryOperation::AddressPatchPayload payload{
            action, addr, argIdx, argPlus};
        op.addressPatch = payload;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      case 0x6: { // XAie_TxnOpcode::XAIE_IO_PREEMPT
        LLVM_DEBUG(llvm::dbgs() << "opcode: PREEMPT (0x06)\n");
        constexpr size_t opSize = sizeof(TxnPreemptHeader);
        if (!requireBytes(i, opSize))
          return std::nullopt;
        const auto *header =
            reinterpret_cast<const TxnPreemptHeader *>(data.data() + i);
        op.cmd.Value = header->level;
        op.cmd.Size = opSize;
        i += opSize;
        break;
      }
      default:
        llvm::errs() << "Unhandled opcode: " << std::to_string(opcode)
                     << " for v1.0 transaction\n";
        return std::nullopt;
      }

      ops.push_back(op);
    }
  } else {
    llvm::errs() << "Unsupported TXN binary version: " << major << "." << minor
                 << "\n";
    return std::nullopt;
  }

  return num_cols;
}

// Translate vector of TransactionBinaryOperation to a sequence of transaction
// ops (npu.write32, npu.maskwrite32, npu.maskpoll, npu.blockwrite). Each
// emitted op gets the per-op `sourceLoc` from AIERT's instruction-range
// bracketing if available; otherwise it falls back to `fallbackLoc` (typically
// the device location).
static LogicalResult
emitTransactionOps(OpBuilder &builder, Location fallbackLoc,
                   std::vector<TransactionBinaryOperation> &operations,
                   std::vector<memref::GlobalOp> &global_data) {

  // One constant per distinct value. They all land in the same block through
  // `builder`, so the first use dominates every later one.
  //
  // Because the first use is what creates the op, callers must bind the
  // operands to locals rather than call this inside an argument list: the
  // evaluation order of function arguments is unspecified, and it decides the
  // order the constants are emitted in.
  llvm::DenseMap<uint32_t, Value> constantCache;
  auto constant = [&](Location loc, uint32_t value) {
    Value &cached = constantCache[value];
    if (!cached)
      cached = AIEX::createConstantI32(builder, loc, value);
    return cached;
  };

  // create the txn ops
  for (auto [op, payload] : llvm::zip(operations, global_data)) {
    Location loc = op.sourceLoc.value_or(fallbackLoc);

    if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_WRITE) {
      Value address = constant(loc, op.cmd.RegOff);
      Value value = constant(loc, op.cmd.Value);
      AIEX::NpuWrite32Op::create(builder, loc, address, value, nullptr, nullptr,
                                 nullptr);
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_BLOCKWRITE) {
      auto memref = memref::GetGlobalOp::create(builder, loc, payload.getType(),
                                                payload.getName());
      AIEX::NpuBlockWriteOp::create(
          builder, loc, builder.getUI32IntegerAttr(op.cmd.RegOff),
          memref.getResult(), nullptr, nullptr, nullptr);
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_MASKWRITE) {
      Value address = constant(loc, op.cmd.RegOff);
      Value value = constant(loc, op.cmd.Value);
      Value mask = constant(loc, op.cmd.Mask);
      AIEX::NpuMaskWrite32Op::create(builder, loc, address, value, mask,
                                     nullptr, nullptr, nullptr);
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_MASKPOLL) {
      Value address = constant(loc, op.cmd.RegOff);
      Value value = constant(loc, op.cmd.Value);
      Value mask = constant(loc, op.cmd.Mask);
      AIEX::NpuMaskPollOp::create(builder, loc, address, value, mask,
                                  /*buffer=*/nullptr, /*column=*/nullptr,
                                  /*row=*/nullptr);
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_TCT) {
      if (!op.sync) {
        llvm::errs() << "Missing sync payload while emitting transaction\n";
        return failure();
      }
      const TransactionBinaryOperation::SyncPayload &sync = *op.sync;
      Value column = constant(loc, sync.column);
      Value row = constant(loc, sync.row);
      Value direction = constant(loc, sync.direction);
      Value channel = constant(loc, sync.channel);
      Value columnCount = constant(loc, sync.columnCount);
      Value rowCount = constant(loc, sync.rowCount);
      AIEX::NpuSyncOp::create(builder, loc, column, row, direction, channel,
                              columnCount, rowCount);
    } else if (op.cmd.Opcode == 0x8 /* XAie_TxnOpcode::XAIE_IO_LOAD_PDI */) {
      if (!op.loadPdi) {
        llvm::errs() << "Missing load_pdi payload while emitting transaction\n";
        return failure();
      }
      const TransactionBinaryOperation::LoadPdiPayload &payloadInfo =
          *op.loadPdi;
      auto idAttr =
          builder.getI32IntegerAttr(static_cast<int32_t>(payloadInfo.id));
      IntegerAttr sizeAttr =
          builder.getI32IntegerAttr(static_cast<int32_t>(payloadInfo.size));

      auto ui64Ty =
          IntegerType::get(builder.getContext(), 64, IntegerType::Unsigned);
      IntegerAttr addressAttr =
          IntegerAttr::get(ui64Ty, llvm::APInt(64, payloadInfo.address));

      AIEX::NpuLoadPdiOp::create(builder, loc, /*device_ref=*/nullptr, idAttr,
                                 sizeAttr, addressAttr,
                                 /*expand_mode=*/nullptr);
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_CUSTOM_OP_DDR_PATCH) {
      if (!op.addressPatch) {
        llvm::errs()
            << "Missing address_patch payload while emitting transaction\n";
        return failure();
      }
      const TransactionBinaryOperation::AddressPatchPayload &patch =
          *op.addressPatch;
      AIEX::NpuAddressPatchOp::create(
          builder, loc, patch.addr,
          /*addr_val=*/mlir::Value(), static_cast<int32_t>(patch.argIdx),
          AIEX::createConstantArgPlus(builder, loc, patch.argPlus));
    } else if (op.cmd.Opcode == 0x6 /*  XAie_TxnOpcode::XAIE_IO_PREEMPT */) {
      auto ui8Ty =
          IntegerType::get(builder.getContext(), 8, IntegerType::Unsigned);
      auto levelAttr = IntegerAttr::get(ui8Ty, llvm::APInt(8, op.cmd.Value));
      AIEX::NpuPreemptOp::create(builder, loc, levelAttr);
    } else {
      llvm::errs() << "Unhandled txn opcode: " << op.cmd.Opcode << "\n";
      return failure();
    }
  }
  return success();
}

// Scans back from the insertion point to the last PDI load, which reprograms
// the array.
static llvm::DenseMap<uint32_t, uint32_t>
registersWrittenSinceLoad(OpBuilder &builder) {
  llvm::DenseMap<uint32_t, uint32_t> registers;
  Block *block = builder.getInsertionBlock();
  if (!block)
    return registers;
  Block::iterator it = builder.getInsertionPoint();
  while (it != block->begin()) {
    Operation &op = *--it;
    if (isa<AIEX::NpuLoadPdiOp>(op))
      break;
    auto packet = dyn_cast<AIEX::NpuControlPacketOp>(op);
    std::optional<ArrayRef<int32_t>> data =
        packet ? packet.getData() : std::nullopt;
    if (!data)
      continue;
    for (auto [i, word] : llvm::enumerate(*data))
      registers.try_emplace(packet.getAddress() + i * sizeof(int32_t), word);
  }
  return registers;
}

// Translate vector of TransactionBinaryOperation to a sequence of control
// packet ops. Each emitted op gets the per-op `sourceLoc` from AIERT's
// instruction-range bracketing if available; otherwise it falls back to
// `fallbackLoc`. A block write becomes packets of at most `maxWords` words.
static LogicalResult
emitControlPacketOps(OpBuilder &builder, Location fallbackLoc,
                     std::vector<TransactionBinaryOperation> &operations,
                     std::vector<memref::GlobalOp> &global_data,
                     const llvm::DenseMap<uint32_t, uint32_t> &initialRegisters,
                     size_t maxWords) {

  auto *ctx = builder.getContext();

  // A control packet writes whole words, so a masked write becomes a write of
  // the value the register would hold after it.
  llvm::DenseMap<uint32_t, uint32_t> registers =
      registersWrittenSinceLoad(builder);
  for (auto [address, value] : initialRegisters)
    registers.try_emplace(address, value);

  // create the control packet ops
  for (auto [op, payload] : llvm::zip(operations, global_data)) {
    Location loc = op.sourceLoc.value_or(fallbackLoc);

    if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_WRITE) {
      registers[op.cmd.RegOff] = op.cmd.Value;
      AIEX::NpuControlPacketOp::create(
          builder, loc, builder.getUI32IntegerAttr(op.cmd.RegOff), nullptr,
          /*opcode*/ builder.getI32IntegerAttr(0),
          /*stream_id*/ builder.getI32IntegerAttr(0),
          DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>(op.cmd.Value)));
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_BLOCKWRITE) {
      auto initialValue = payload.getInitialValue();
      if (!initialValue)
        continue;
      auto blockWriteData = dyn_cast<DenseIntElementsAttr>(*initialValue);
      if (!blockWriteData) {
        payload.emitError(
            "Global symbol initial value is not a dense int array");
        break;
      }
      auto blockWriteDataValues = blockWriteData.getValues<int32_t>();
      // Split block write data into packets of at most maxWords words.
      int currAddr = op.cmd.RegOff;
      for (size_t i = 0; i < blockWriteDataValues.size(); i += maxWords) {
        auto last = std::min(blockWriteDataValues.size(), i + maxWords);
        SmallVector<int32_t> splitData =
            SmallVector<int32_t>(blockWriteDataValues.begin() + i,
                                 blockWriteDataValues.begin() + last);
        for (auto [j, word] : llvm::enumerate(splitData))
          registers[currAddr + j * sizeof(int32_t)] = word;
        AIEX::NpuControlPacketOp::create(
            builder, loc, builder.getUI32IntegerAttr(currAddr), nullptr,
            /*opcode*/ builder.getI32IntegerAttr(0),
            /*stream_id*/ builder.getI32IntegerAttr(0),
            DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>(splitData)));
        currAddr += splitData.size() * sizeof(int32_t);
      }

    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_MASKWRITE) {
      uint32_t &reg = registers[op.cmd.RegOff];
      reg = (reg & ~op.cmd.Mask) | (op.cmd.Value & op.cmd.Mask);
      int32_t value = reg;
      AIEX::NpuControlPacketOp::create(
          builder, loc, builder.getUI32IntegerAttr(op.cmd.RegOff), nullptr,
          /*opcode*/ builder.getI32IntegerAttr(0),
          /*stream_id*/ builder.getI32IntegerAttr(0),
          DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>(value)));
    } else if (op.cmd.Opcode == XAie_TxnOpcode::XAIE_IO_MASKPOLL) {
      llvm::errs() << "control-packet configuration cannot express a mask "
                      "poll\n";
      return failure();
    } else {
      llvm::errs() << "Unhandled txn opcode: " << op.cmd.Opcode << "\n";
      return failure();
    }
  }
  return success();
}

// Take transaction operations and insert them at the _current_ insertion point
// of the supplied builder. With `writesAsBlockWrites`, every plain write
// becomes a one-word block write; a masked write is an error.
static LogicalResult convertTransactionOpsToMLIR(
    OpBuilder builder, AIE::AIEToConfigurationOutputType outputType,
    std::vector<TransactionBinaryOperation> &operations,
    AIEX::BlockwriteData &blockwriteData,
    const llvm::DenseMap<uint32_t, uint32_t> &initialRegisters = {},
    bool writesAsBlockWrites = false) {

  if (writesAsBlockWrites)
    for (auto &op : operations) {
      if (op.cmd.Opcode == XAIE_IO_MASKWRITE)
        return blockwriteData.getDevice().emitOpError(
            "cannot write a masked write as a block write");
      if (op.cmd.Opcode != XAIE_IO_WRITE)
        continue;
      // The payload points at the op's own value; the global copies it below.
      op.cmd.Opcode = XAIE_IO_BLOCKWRITE;
      op.cmd.DataPtr = reinterpret_cast<uint64_t>(&op.cmd.Value);
      op.cmd.Size = sizeof(op.cmd.Value);
    }

  // for each blockwrite in the binary, find or create a GlobalOp with the data
  // at the device level
  std::vector<memref::GlobalOp> global_data;
  DeviceOp device = blockwriteData.getDevice();
  Location loc = device.getLoc();
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(device.getBody());
    for (auto &op : operations) {
      if (op.cmd.Opcode != XAIE_IO_BLOCKWRITE) {
        global_data.emplace_back(nullptr);
        continue;
      }
      const uint32_t *d = reinterpret_cast<const uint32_t *>(op.cmd.DataPtr);
      global_data.push_back(blockwriteData.getOrCreate(
          builder, loc, ArrayRef<uint32_t>(d, op.cmd.Size / 4)));
    }
  }

  // create the txn ops
  if (outputType == AIE::AIEToConfigurationOutputType::Transaction) {
    if (failed(emitTransactionOps(builder, loc, operations, global_data)))
      return failure();
  } else if (outputType == AIE::AIEToConfigurationOutputType::ControlPacket) {
    if (failed(emitControlPacketOps(
            builder, loc, operations, global_data, initialRegisters,
            device.getTargetModel().getCtrlPktMaxPayloadWords())))
      return failure();
  } else {
    llvm_unreachable("bad output type");
  }

  return success();
}

// Convert (disassemble) a transaction binary to MLIR. On success return a new
// ModuleOp containing a DeviceOp containing a runtime sequence with the
// transaction binary encoded as a sequence of npu.write32, npu.maskwrite32,
// npu.maskpoll and npu.blockwrite operations. On failure return std::nullopt.
std::optional<mlir::ModuleOp>
xilinx::AIE::convertTransactionBinaryToMLIR(mlir::MLIRContext *ctx,
                                            std::vector<uint8_t> &binary) {

  // parse the binary
  std::vector<TransactionBinaryOperation> operations;
  auto c = parseTransactionBinary(binary, operations);
  if (!c) {
    llvm::errs() << "Failed to parse binary\n";
    return std::nullopt;
  }
  int columns = *c;

  // write32/maskwrite32/sync/address_patch now carry their integer fields as
  // SSA operands materialized via arith.constant, so ensure the dialect is
  // loaded before emitting them.
  ctx->getOrLoadDialect<mlir::arith::ArithDialect>();

  auto loc = mlir::UnknownLoc::get(ctx);

  // create a new ModuleOp and set the insertion point
  auto module = ModuleOp::create(loc);
  OpBuilder builder(module.getBodyRegion());
  builder.setInsertionPointToStart(module.getBody());

  // create aie.device
  std::vector<AIEDevice> devices{AIEDevice::npu1_1col, AIEDevice::npu1_2col,
                                 AIEDevice::npu1_3col, AIEDevice::npu1};
  auto device = DeviceOp::create(builder, loc, devices[columns - 1],
                                 DeviceOp::getDefaultDeviceName(), nullptr);
  device.getRegion().emplaceBlock();
  DeviceOp::ensureTerminator(device.getBodyRegion(), builder, loc);
  builder.setInsertionPointToStart(device.getBody());

  // convert the parsed ops to MLIR
  AIEX::BlockwriteData blockwriteData(device, "config_blockwrite_data_");
  if (failed(convertTransactionOpsToMLIR(
          builder, AIE::AIEToConfigurationOutputType::Transaction, operations,
          blockwriteData)))
    return std::nullopt;

  return module;
}

// Insert the ops of the transaction `ctl` recorded, as `outputType`.
static LogicalResult
insertRecordedTransaction(AIERTControl &ctl, OpBuilder &builder,
                          AIE::AIEToConfigurationOutputType outputType,
                          AIEX::BlockwriteData &blockwriteData,
                          DeviceOp configured = {},
                          bool writesAsBlockWrites = false) {
  // Export the transactions to a binary buffer
  std::vector<uint8_t> txn_data = ctl.exportSerializedTransaction();

  // parse the binary data
  std::vector<TransactionBinaryOperation> operations;
  if (!parseTransactionBinary(txn_data, operations)) {
    llvm::errs() << "Failed to parse binary\n";
    return failure();
  }

  // Attach per-op source locations from AIERT's instruction-range bracketing.
  // AIERTControl already projected those onto the serialized transaction's
  // operations, so the indices line up with what the parser reproduced here.
  // Ops with no bracketed location keep std::nullopt and inherit the device
  // fallback location at emit time.
  const std::vector<mlir::Location> &opLocs = ctl.getTxnOpLocs();
  // Sharp edge: that projection models how aie-codegen's serializer maps
  // recorded commands to binary operations. A count disagreement means the
  // model has drifted from the pinned aie-codegen and every index past the
  // divergence is mislabeled -- fail loudly instead of silently. An empty
  // vector just means nothing was bracketed.
  if (!opLocs.empty() && opLocs.size() != operations.size())
    llvm::reportFatalInternalError(
        "txn loc/op count mismatch: AIERTControl's command-to-operation "
        "projection disagrees with the transaction parser; aie-codegen's "
        "serializer has drifted from projectCmdLocsOntoSerializedOps");
  for (size_t i = 0, e = std::min(opLocs.size(), operations.size()); i < e; ++i)
    if (!isa<UnknownLoc>(opLocs[i]))
      operations[i].sourceLoc = opLocs[i];

  llvm::DenseMap<uint32_t, uint32_t> initialRegisters;
  if (outputType == AIEToConfigurationOutputType::ControlPacket && configured &&
      configured.getOverlayAttr()) {
    auto overlay = SymbolTable::lookupNearestSymbolFrom<DeviceOp>(
        configured->getParentOp(), configured.getOverlayAttr());
    if (!overlay)
      return configured.emitOpError("references an unknown overlay device");
    AIERTControl overlayCtl(overlay.getTargetModel());
    if (failed(overlayCtl.setIOBackend(false, false)))
      return failure();
    overlayCtl.startTransaction();
    if (failed(overlayCtl.configureSwitches(overlay)))
      return failure();
    auto overlayData = overlayCtl.exportSerializedTransaction();
    std::vector<TransactionBinaryOperation> overlayOps;
    if (!parseTransactionBinary(overlayData, overlayOps))
      return failure();
    // Masked writes must preserve fields installed by the overlay's PDI.
    for (const auto &op : overlayOps) {
      uint32_t &value = initialRegisters[op.cmd.RegOff];
      if (op.cmd.Opcode == XAIE_IO_WRITE)
        value = op.cmd.Value;
      else if (op.cmd.Opcode == XAIE_IO_MASKWRITE)
        value = (value & ~op.cmd.Mask) | (op.cmd.Value & op.cmd.Mask);
      else
        return overlay.emitOpError("has a non-register switch configuration");
    }
  }
  return convertTransactionOpsToMLIR(
      builder, outputType, operations, blockwriteData, initialRegisters,
      writesAsBlockWrites &&
          outputType == AIEToConfigurationOutputType::Transaction);
}

// Classify generated setup writes before activation, while the core and
// its DMA channels are idle. Record the decision on the packet so neither
// consumer of the stream layout needs to look up the register again.
static bool isBatchableSetupWrite(const AIETargetModel &tm,
                                  AIEX::NpuControlPacketOp packet) {
  auto data = packet.getData();
  if (packet.getOpcode() != 0 || !data || data->size() != 1)
    return false;
  TileID tile = tm.getTileFromAddress(packet.getAddress());
  if (!tm.isCoreTile(tile.col, tile.row))
    return false;
  const RegisterInfo *reg = tm.lookupRegisterByAddress(packet.getAddress());
  if (!reg)
    return false;
  StringRef name = reg->name;
  unsigned index;
  if (name.consume_front("LOCK"))
    return name.consume_back("_VALUE") && !name.getAsInteger(10, index);

  // Only the data ports. Leave the live control overlay, the 32-bit
  // switch and unknown register families out of these batches.
  if (!name.consume_front("STREAM_SWITCH_MANAGER_CONFIG_") &&
      !name.consume_front("STREAM_SWITCH_SUBORDINATE_CONFIG_"))
    return false;
  auto [port, channel] = name.rsplit('_');
  return !channel.getAsInteger(10, index) &&
         (port == "AIE_CORE" || port == "DMA" || port == "NORTH" ||
          port == "SOUTH" || port == "EAST" || port == "WEST");
}

LogicalResult xilinx::AIE::generateAndInsertConfigOps(
    OpBuilder &builder, xilinx::AIE::DeviceOp device,
    AIEX::BlockwriteData &blockwriteData, llvm::StringRef clElfDir,
    AIE::AIEToConfigurationOutputType outputType, bool skipCtrlPktOverlay) {
  const AIETargetModel &targetModel =
      (const AIETargetModel &)device.getTargetModel();

  if (!targetModel.hasProperty(AIETargetModel::IsNPU))
    return failure();
  if (failed(AIERTControl::isSupported(device, targetModel)))
    return failure();

  bool aieSim = false;
  bool xaieDebug = false;

  AIERTControl ctl(targetModel);
  if (failed(ctl.setIOBackend(aieSim, xaieDebug)))
    return failure();

  // On AIE4 an uninitialized lock starts at zero, as after the reset the
  // configuration starts with, not at what an earlier dispatch left.
  ctl.zeroUninitializedLocks = isa<AIE4TargetModel>(targetModel);

  // start collecting transactions
  ctl.startTransaction();

  DeviceOp configured = skipCtrlPktOverlay ? device : DeviceOp{};
  bool controlPackets =
      outputType == AIEToConfigurationOutputType::ControlPacket;
  AIEX::ControlPacketBarrierOp setup;
  if (controlPackets) {
    setup = AIEX::ControlPacketBarrierOp::create(builder, device.getLoc());
    setup.setIndependent(true);
  }
  if ((!device.getOps<CoreOp>().empty() &&
       failed(ctl.addAieElfs(device, clElfDir, aieSim))) ||
      failed(ctl.addInitConfig(device, skipCtrlPktOverlay)))
    return failure();
  if (controlPackets) {
    if (failed(insertRecordedTransaction(ctl, builder, outputType,
                                         blockwriteData, configured)))
      return failure();
    auto boundary =
        AIEX::ControlPacketBarrierOp::create(builder, device.getLoc());
    boundary.setIndependent(true);
    if (skipCtrlPktOverlay && targetModel.getTargetArch() == AIEArch::AIE4) {
      for (Operation &op : llvm::make_range(std::next(setup->getIterator()),
                                            boundary->getIterator()))
        if (auto packet = dyn_cast<AIEX::NpuControlPacketOp>(op);
            packet && isBatchableSetupWrite(targetModel, packet))
          packet->setAttr(AIEX::ControlPacketStream::setupAttr,
                          builder.getUnitAttr());
    }
    ctl.clearTransaction();
    ctl.startTransaction();
  }
  if (failed(ctl.addDmaActivation(device)) ||
      (!device.getOps<CoreOp>().empty() && failed(ctl.addCoreEnable(device))))
    return failure();
  if (failed(insertRecordedTransaction(ctl, builder, outputType, blockwriteData,
                                       configured)))
    return failure();
  if (controlPackets)
    AIEX::ControlPacketBarrierOp::create(builder, device.getLoc());
  return success();
}

namespace {

using LockAddress = std::tuple<int32_t, int32_t, int32_t>;
using LockAcquire = std::pair<LockAction, int32_t>;

static std::optional<LockAddress> getLockAddress(UseLockOp use) {
  auto lock = use.getLock().getDefiningOp<LockOp>();
  if (!lock)
    return std::nullopt;
  auto lockId = lock.getLockID();
  if (!lockId)
    return std::nullopt;
  auto tile = lock.getTileOp();
  return LockAddress{tile.colIndex(), tile.rowIndex(), *lockId};
}

static std::optional<LockAcquire> getLockAcquire(UseLockOp use) {
  APInt value;
  if (!matchPattern(use.getValue(), m_ConstantInt(&value)))
    return std::nullopt;
  return LockAcquire{use.getAction(), value.getSExtValue()};
}

static CoreLockAcquiresAttr collectCoreLockAcquires(CoreOp core) {
  if (core.getElfFile())
    return core.getLockAcquiresAttr();
  llvm::SetVector<LockAcquireAttr> acquires;
  llvm::DenseSet<Operation *> visited;
  SmallVector<Operation *> pending{core};
  bool unknown = false;
  while (!pending.empty()) {
    Operation *operation = pending.pop_back_val();
    if (!visited.insert(operation).second)
      continue;
    operation->walk([&](UseLockOp use) {
      if (use.release())
        return;
      auto address = getLockAddress(use);
      auto acquire = getLockAcquire(use);
      if (!address || !acquire) {
        unknown = true;
        return;
      }
      auto [column, row, lockId] = *address;
      auto [action, value] = *acquire;
      acquires.insert(LockAcquireAttr::get(core.getContext(), column, row,
                                           lockId, action, value));
    });
    operation->walk([&](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && !callee.isExternal())
        pending.push_back(callee);
      else if (!callee ||
               !callee->getAttrOfType<UnitAttr>("aie.no_lock_acquires"))
        unknown = true;
    });
    operation->walk([&](Operation *nested) {
      if ((isa<CallOpInterface>(nested) && !isa<func::CallOp>(nested)) ||
          isa<LLVM::CallIntrinsicOp, LLVM::InlineAsmOp>(nested))
        unknown = true;
    });
  }
  return CoreLockAcquiresAttr::get(core.getContext(), !unknown,
                                   acquires.getArrayRef());
}

struct LockAcquireSummary {
  std::set<LockAcquire> acquires;
  SmallVector<CoreOp> cores;
  bool unknown = false;

  std::optional<int32_t> getSatisfyingValue(uint32_t maximum) const {
    if (unknown || acquires.empty())
      return std::nullopt;
    int32_t lowerBound = 0;
    std::optional<int32_t> equality;
    for (auto [action, value] : acquires) {
      if (value < 0 || static_cast<uint32_t>(value) > maximum)
        return std::nullopt;
      if (action == LockAction::AcquireGreaterEqual && value != 0) {
        lowerBound = std::max(lowerBound, value);
      } else {
        if (equality && *equality != value)
          return std::nullopt;
        equality = value;
      }
    }
    if (equality && *equality < lowerBound)
      return std::nullopt;
    return equality.value_or(lowerBound);
  }
};

struct CoreLockAcquireAnalysis {
  std::map<LockAddress, LockAcquireSummary> locks;
  llvm::DenseMap<CoreOp, std::set<LockAddress>> coreLocks;
  llvm::DenseSet<CoreOp> unsupported;

  explicit CoreLockAcquireAnalysis(DeviceOp device) {
    const auto &model = device.getTargetModel();
    for (auto core : device.getOps<CoreOp>()) {
      auto summary = collectCoreLockAcquires(core);
      if (!summary) {
        core.emitWarning("teardown cannot determine lock acquires for an ELF "
                         "without lock_acquires; skipping device "
                         "lock draining");
        unsupported.insert(core);
        continue;
      }
      if (!summary.getComplete()) {
        core.emitWarning("teardown cannot determine every lock acquire: "
                         "unresolved locks, dynamic values, or opaque callees; "
                         "skipping device lock draining");
        unsupported.insert(core);
        continue;
      }
      for (LockAcquireAttr acquire : summary.getAcquires()) {
        LockAddress address{acquire.getColumn(), acquire.getRow(),
                            acquire.getLockId()};
        auto &lock = locks[address];
        lock.acquires.emplace(acquire.getAction(), acquire.getValue());
        if (coreLocks[core].insert(address).second)
          lock.cores.push_back(core);
      }
    }
    if (!unsupported.empty()) {
      for (auto core : device.getOps<CoreOp>())
        unsupported.insert(core);
      return;
    }
    device.walkOutsideRuntimeSequences<UseLockOp>([&](UseLockOp use) {
      if (use->getParentOfType<CoreOp>() || use.release() || !use.getAcqEn())
        return;
      auto address = getLockAddress(use);
      if (!address)
        return;
      auto found = locks.find(*address);
      if (found == locks.end())
        return;
      auto acquire = getLockAcquire(use);
      if (!acquire)
        found->second.unknown = true;
      else
        found->second.acquires.insert(*acquire);
    });
    for (auto &[address, lock] : locks) {
      auto [column, row, lockId] = address;
      bool competing = lock.cores.size() > 1;
      bool incompatible = !lock.getSatisfyingValue(model.getMaxLockValue());
      if (!competing && !incompatible)
        continue;
      for (auto core : lock.cores) {
        core.emitWarning()
            << "teardown cannot drain lock " << lockId << " on tile (" << column
            << ", " << row << "): "
            << (competing ? "multiple cores may consume the supplied count"
                          : "no single writable value satisfies every acquire")
            << "; skipping core lock draining";
        unsupported.insert(core);
      }
    }
  }
};

static LogicalResult
insertCoreLockDrain(OpBuilder &builder, DeviceOp device,
                    AIEX::BlockwriteData &blockwriteData,
                    AIEToConfigurationOutputType outputType) {
  const auto &model = device.getTargetModel();
  if (!model.hasProperty(AIETargetModel::UsesSemaphoreLocks))
    return success();
  CoreLockAcquireAnalysis analysis(device);
  std::set<LockAddress> candidates;
  SmallVector<CoreOp> cores;
  for (auto core : device.getOps<CoreOp>()) {
    auto found = analysis.coreLocks.find(core);
    if (analysis.unsupported.contains(core) ||
        found == analysis.coreLocks.end())
      continue;
    candidates.insert(found->second.begin(), found->second.end());
    cores.push_back(core);
  }
  auto tileAddress = [&](int32_t column, int32_t row) {
    return model.getTileAddress(column, row);
  };
  auto pollCoreStatus = [&](CoreOp core, uint32_t maskValue) {
    auto tile = core.getTileOp();
    auto constant = [&](uint32_t value) {
      return arith::ConstantOp::create(builder, core.getLoc(),
                                       builder.getI32IntegerAttr(value));
    };
    Value status =
        constant(tileAddress(tile.colIndex(), tile.rowIndex()) | 0x32004);
    Value zero = constant(0);
    Value mask = constant(maskValue);
    AIEX::NpuMaskPollOp::create(builder, core.getLoc(), status, zero, mask,
                                nullptr, nullptr, nullptr);
  };
  std::vector<TransactionBinaryOperation> writes;
  for (auto address : candidates) {
    auto [column, row, lockId] = address;
    auto localAddress = model.getLocalLockAddress(lockId, TileID{column, row});
    auto value =
        analysis.locks.at(address).getSatisfyingValue(model.getMaxLockValue());
    if (!localAddress || !value)
      return device.emitOpError(
          "teardown lock drain requires a valid lock address and value");
    TransactionBinaryOperation write{};
    write.cmd.Opcode = XAie_TxnOpcode::XAIE_IO_WRITE;
    write.cmd.RegOff = tileAddress(column, row) | *localAddress;
    write.cmd.Value = *value;
    write.sourceLoc = device.getLoc();
    writes.push_back(write);
  }
  if (!writes.empty())
    for (auto core : device.getOps<CoreOp>())
      pollCoreStatus(core, 0x1);
  if (!writes.empty() &&
      outputType == AIEToConfigurationOutputType::ControlPacket) {
    auto boundary =
        AIEX::ControlPacketBarrierOp::create(builder, device.getLoc());
    boundary.setIndependent(true);
  }
  if (failed(convertTransactionOpsToMLIR(builder, outputType, writes,
                                         blockwriteData, {})))
    return failure();
  for (auto core : cores)
    pollCoreStatus(core, 0x3c0);
  return success();
}

struct AIEAnnotateCoreLockAcquiresPass
    : xilinx::impl::AIEAnnotateCoreLockAcquiresBase<
          AIEAnnotateCoreLockAcquiresPass> {
  void runOnOperation() override {
    getOperation().walk([](CoreOp core) {
      if (auto summary = collectCoreLockAcquires(core))
        core.setLockAcquiresAttr(summary);
    });
  }
};

} // namespace

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
xilinx::AIE::createAIEAnnotateCoreLockAcquiresPass() {
  return std::make_unique<AIEAnnotateCoreLockAcquiresPass>();
}

LogicalResult xilinx::AIE::generateAndInsertTeardownOps(
    OpBuilder &builder, xilinx::AIE::DeviceOp device,
    AIEX::BlockwriteData &blockwriteData,
    AIE::AIEToConfigurationOutputType outputType, bool skipCtrlPktOverlay) {
  const AIETargetModel &targetModel =
      (const AIETargetModel &)device.getTargetModel();
  if (!targetModel.hasProperty(AIETargetModel::IsNPU))
    return failure();
  if (isa<AIE4TargetModel>(targetModel))
    return device.emitOpError(
        "cannot be torn down through aie-codegen on the AIE4 architecture yet");
  if (failed(AIERTControl::isSupported(device, targetModel)))
    return failure();

  AIERTControl ctl(targetModel);
  if (failed(ctl.setIOBackend(/*aieSim=*/false, /*xaieDebug=*/false)))
    return failure();
  ctl.startTransaction();
  if (failed(ctl.teardownSwitches(device, skipCtrlPktOverlay)) ||
      failed(ctl.disableCores(device)) || failed(ctl.resetDmaChannels(device)))
    return failure();
  if (outputType == AIEToConfigurationOutputType::ControlPacket) {
    auto boundary =
        AIEX::ControlPacketBarrierOp::create(builder, device.getLoc());
    boundary.setIndependent(true);
  }
  if (failed(
          insertRecordedTransaction(ctl, builder, outputType, blockwriteData,
                                    skipCtrlPktOverlay ? device : DeviceOp{})))
    return failure();
  return insertCoreLockDrain(builder, device, blockwriteData, outputType);
}

LogicalResult xilinx::AIE::generateAndInsertPartitionResetOps(
    OpBuilder &builder, xilinx::AIE::DeviceOp device,
    AIEX::BlockwriteData &blockwriteData,
    AIE::AIEToConfigurationOutputType outputType, Operation *incoming) {
  const AIETargetModel &targetModel =
      (const AIETargetModel &)device.getTargetModel();
  // Checked first: an AIERTControl cannot be made for every target.
  if (!isa<AIE4TargetModel>(targetModel))
    return device.emitOpError(
        "the partition reset is only written as registers on AIE4; elsewhere "
        "aie-expand-load-pdi lowers aiex.npu.write_reset to the load of an "
        "empty device");

  AIERTControl ctl(targetModel);
  if (failed(ctl.setIOBackend(/*aieSim=*/false, /*xaieDebug=*/false)))
    return failure();
  ctl.startTransaction();
  if (failed(
          ctl.addPartitionReset(device, dyn_cast_or_null<DeviceOp>(incoming))))
    return failure();
  // Every reset write is a plain write of a known value, so all of them can go
  // as block writes (and through uC DMA).
  return insertRecordedTransaction(ctl, builder, outputType, blockwriteData,
                                   /*configured=*/{},
                                   /*writesAsBlockWrites=*/true);
}

LogicalResult
xilinx::AIE::insertConfigOps(ArrayRef<std::pair<Operation *, DeviceOp>> sites,
                             AIE::AIEToConfigurationOutputType outputType) {
  bool ctrlPkt = outputType == AIE::AIEToConfigurationOutputType::ControlPacket;
  // Indexed by what the site writes: a configuration, a teardown or a reset.
  enum Kind { Config, Teardown, Reset };
  std::array<llvm::DenseMap<DeviceOp, AIEX::BlockwriteData>, 3> blockwriteData;
  std::array<llvm::DenseMap<std::pair<Operation *, Operation *>,
                            std::unique_ptr<Block>>,
             3>
      configs;
  struct ConstantPool {
    Operation *last = nullptr;
    llvm::DenseMap<Attribute, Value> values;
  };
  llvm::DenseMap<Operation *, ConstantPool> pools;
  for (auto [at, configured] : sites) {
    auto device = at->getParentOfType<DeviceOp>();
    if (!device)
      return at->emitError("expected to be nested under an aie.device op");
    Kind kind = isa<AIEX::NpuWriteTeardownOp>(at) ? Teardown
                : isa<AIEX::NpuWriteResetOp>(at)  ? Reset
                                                  : Config;
    std::unique_ptr<Block> &config = configs[kind][{configured, device}];
    if (!config) {
      static constexpr const char *prefixes[] = {"loadpdi_", "teardown_",
                                                 "reset_"};
      AIEX::BlockwriteData &payloads =
          blockwriteData[kind]
              .try_emplace(device, device, prefixes[kind])
              .first->second;
      auto generated = std::make_unique<Block>();
      OpBuilder configBuilder(at->getContext());
      configBuilder.setInsertionPointToEnd(generated.get());
      LogicalResult result =
          kind == Teardown
              ? generateAndInsertTeardownOps(configBuilder, configured,
                                             payloads, outputType)
          : kind == Reset
              ? generateAndInsertPartitionResetOps(configBuilder, configured,
                                                   payloads, outputType)
              : generateAndInsertConfigOps(configBuilder, configured, payloads,
                                           /*clElfDir=*/"", outputType,
                                           /*skipCtrlPktOverlay=*/ctrlPkt);
      if (failed(result))
        return at->emitError(kind == Teardown ? "Failed to generate teardown "
                                                "operations"
                             : kind == Reset  ? "Failed to generate reset "
                                                "operations"
                                              : "Failed to generate "
                                                "configuration operations");
      config = std::move(generated);
    }
    auto seq = at->getParentOfType<RuntimeSequenceOp>();
    ConstantPool *pool = seq ? &pools[seq] : nullptr;
    OpBuilder builder(at);
    IRMapping mapping;
    for (Operation &op : *config) {
      Attribute key;
      if (auto constant = dyn_cast<arith::ConstantOp>(op))
        key = constant.getValue();
      else if (auto global = dyn_cast<memref::GetGlobalOp>(op))
        key = global.getNameAttr();
      if (!pool || !key) {
        builder.clone(op, mapping);
        continue;
      }
      Value &pooled = pool->values[key];
      if (!pooled) {
        OpBuilder::InsertionGuard guard(builder);
        if (pool->last)
          builder.setInsertionPointAfter(pool->last);
        else
          builder.setInsertionPointToStart(&seq.getBody().front());
        pool->last = builder.clone(op);
        pooled = pool->last->getResult(0);
      }
      mapping.map(op.getResult(0), pooled);
    }
  }
  return success();
}

LogicalResult
xilinx::AIE::inlineWriteConfigs(ModuleOp module,
                                llvm::function_ref<void()> afterInsert) {
  SmallVector<std::pair<Operation *, DeviceOp>> sites;
  WalkResult walk = module.walk([&](Operation *write) {
    // A reset writes the partition of the device that holds the sequence.
    if (isa<AIEX::NpuWriteResetOp>(write)) {
      sites.emplace_back(write, write->getParentOfType<DeviceOp>());
      return WalkResult::advance();
    }
    FlatSymbolRefAttr ref;
    if (auto config = dyn_cast<AIEX::NpuWriteConfigOp>(write))
      ref = config.getDeviceRefAttr();
    else if (auto teardown = dyn_cast<AIEX::NpuWriteTeardownOp>(write))
      ref = teardown.getDeviceRefAttr();
    else
      return WalkResult::advance();
    auto configured = module.lookupSymbol<DeviceOp>(ref);
    if (!configured) {
      write->emitOpError() << ref << " is not a device";
      return WalkResult::interrupt();
    }
    sites.emplace_back(write, configured);
    return WalkResult::advance();
  });
  if (walk.wasInterrupted() ||
      failed(insertConfigOps(sites, AIEToConfigurationOutputType::Transaction)))
    return failure();
  if (afterInsert)
    afterInsert();
  for (auto [write, configured] : sites)
    write->erase();
  return success();
}

// Whether `device`'s program configures, loads or writes another device.
static bool configuresOtherDevices(AIE::DeviceOp device) {
  StringRef self = device.getSymName();
  return device
      .walk([&](Operation *op) {
        std::optional<StringRef> other;
        if (auto configure = dyn_cast<AIEX::ConfigureOp>(op))
          other = configure.getSymbol();
        else if (auto load = dyn_cast<AIEX::NpuLoadPdiOp>(op))
          other = load.getDeviceRef();
        else if (auto load = dyn_cast<AIEX::CertLoadPdiOp>(op))
          other = load.getSymbol();
        else if (auto write = dyn_cast<AIEX::NpuWriteConfigOp>(op))
          other = write.getDeviceRef();
        return other && *other != self ? WalkResult::interrupt()
                                       : WalkResult::advance();
      })
      .wasInterrupted();
}

// Whether `device` configures nothing beyond its stream switch routing. Any
// op not listed (a core, buffer, lock, DMA, ...) is configuration of its own.
static bool configuresOnlyRouting(AIE::DeviceOp device) {
  return llvm::all_of(
      device.getBody()->without_terminator(), [](Operation &op) {
        return isa<AIE::TileOp, AIE::SwitchboxOp, AIE::ShimMuxOp, AIE::FlowOp,
                   AIE::PacketFlowOp, AIE::WireOp, AIE::ShimDMAAllocationOp,
                   AIE::RuntimeSequenceOp, memref::GlobalOp>(op) ||
               isa_and_nonnull<AIEX::AIEXDialect>(op.getDialect());
      });
}

bool xilinx::AIE::isPureDispatcher(DeviceOp device) {
  return isa<AIE4TargetModel>(device.getTargetModel()) &&
         configuresOtherDevices(device) && configuresOnlyRouting(device);
}

static LogicalResult
convertAIEToConfiguration(AIE::DeviceOp device, StringRef clElfDir,
                          AIE::AIEToConfigurationOutputType outputType) {

  OpBuilder builder(device.getBodyRegion());
  // search for aiex.configure ops in runtime sequences by walking the device
  // and collect them in a vector. If there are none, create a new runtime
  // sequence. Otherwise assume the insertion point is the first
  // aiex.configure op.
  auto loc = device.getLoc();
  SmallVector<AIEX::ConfigureOp> configureOps;
  device.walk([&](AIEX::ConfigureOp op) { configureOps.push_back(op); });

  if (configureOps.empty()) {
    // create aiex.runtime_sequence
    int id = 0;
    std::string seq_name = "configure";
    while (device.lookupSymbol(seq_name))
      seq_name = "configure" + std::to_string(id++);
    StringAttr seq_sym_name = builder.getStringAttr(seq_name);
    auto seq = AIE::RuntimeSequenceOp::create(
        builder, loc, seq_sym_name, BoolAttr{}, AIE::TraceBufferAttr{},
        ArrayAttr{}, ArrayAttr{});
    // A user sequence may already own the name `configure`; consumers find
    // the configuration by this tag.
    AIE::AIEDialect::GeneratedConfigureAttrHelper(device.getContext())
        .setAttr(seq, builder.getUnitAttr());
    seq.getBody().push_back(new Block);
    builder.setInsertionPointToStart(&seq.getBody().front());
  } else {
    builder.setInsertionPoint(configureOps.front());
  }

  // A pure dispatcher gets no configuration: otherwise it would have to be
  // loaded too, alternating with its targets', so no load is skipped on a
  // repeated dispatch.
  AIEX::BlockwriteData blockwriteData(device, "config_blockwrite_data_");
  if (!isPureDispatcher(device) &&
      failed(generateAndInsertConfigOps(builder, device, blockwriteData,
                                        clElfDir, outputType)))
    return failure();

  // If we chose the first aiex.configure as insertion point, erase it
  // and inline its child operations.
  if (!configureOps.empty()) {
    // splice the body into the current insertion point
    builder.getBlock()->getOperations().splice(
        builder.getInsertionPoint(),
        configureOps.front().getBody().front().getOperations());
    configureOps.front().erase();
  }

  return success();
}

namespace {

template <typename BaseClass, AIE::AIEToConfigurationOutputType MyOutputType>
struct ConvertAIEToConfigurationPass : BaseClass {
  std::string &ref_clElfDir;
  std::string &ref_clDeviceName;
  ConvertAIEToConfigurationPass(std::string &clElfDir,
                                std::string &clDeviceName)
      : ref_clElfDir(clElfDir), ref_clDeviceName(clDeviceName) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect, AIEX::AIEXDialect,
                    arith::ArithDialect>();
  }

  void runOnOperation() override {
    AIE::DeviceOp deviceOp = BaseClass::getOperation();
    if (!ref_clDeviceName.empty() &&
        deviceOp.getSymName() != ref_clDeviceName) {
      return;
    }
    if (failed(
            convertAIEToConfiguration(deviceOp, ref_clElfDir, MyOutputType))) {
      return BaseClass::signalPassFailure();
    }
  }
};

struct ConvertAIEToTransactionPass
    : ConvertAIEToConfigurationPass<
          xilinx::impl::ConvertAIEToTransactionBase<
              ConvertAIEToTransactionPass>,
          AIE::AIEToConfigurationOutputType::Transaction> {
  ConvertAIEToTransactionPass()
      : ConvertAIEToConfigurationPass<
            xilinx::impl::ConvertAIEToTransactionBase<
                ConvertAIEToTransactionPass>,
            AIE::AIEToConfigurationOutputType::Transaction>(clElfDir,
                                                            clDeviceName) {}
};

struct ConvertAIEToControlPacketsPass
    : ConvertAIEToConfigurationPass<
          xilinx::impl::ConvertAIEToControlPacketsBase<
              ConvertAIEToControlPacketsPass>,
          AIE::AIEToConfigurationOutputType::ControlPacket> {
  ConvertAIEToControlPacketsPass()
      : ConvertAIEToConfigurationPass<
            xilinx::impl::ConvertAIEToControlPacketsBase<
                ConvertAIEToControlPacketsPass>,
            AIE::AIEToConfigurationOutputType::ControlPacket>(clElfDir,
                                                              clDeviceName) {}
};

} // end anonymous namespace

std::unique_ptr<mlir::OperationPass<xilinx::AIE::DeviceOp>>
xilinx::AIE::createConvertAIEToTransactionPass() {
  return std::make_unique<ConvertAIEToTransactionPass>();
}

std::unique_ptr<mlir::OperationPass<xilinx::AIE::DeviceOp>>
xilinx::AIE::createConvertAIEToControlPacketsPass() {
  return std::make_unique<ConvertAIEToControlPacketsPass>();
}
