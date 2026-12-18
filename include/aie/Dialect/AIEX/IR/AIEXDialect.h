//===- AIEDialect.h ---------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_AIEX_DIALECT_H
#define MLIR_AIEX_DIALECT_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "mlir/IR/BuiltinAttributes.h"

// Include dialect declarations such as parseAttributes, parseType
#include "aie/Dialect/AIEX/IR/AIEXDialect.h.inc"
#include "aie/Dialect/AIEX/IR/AIEXEnums.h"
#include "mlir/IR/Operation.h"

#include "aie/Dialect/AIEX/IR/AIEXInterfaces.h.inc"

#define GET_ATTRDEF_CLASSES
#include "aie/Dialect/AIEX/IR/AIEXAttrDefs.h.inc"

// include TableGen generated Op definitions
#define GET_OP_CLASSES
#include "aie/Dialect/AIEX/IR/AIEX.h.inc"

#define GET_TYPEDEF_CLASSES
#include "aie/Dialect/AIEX/IR/AIEXTypes.h.inc"

#include "llvm/ADT/StringRef.h"

#include <optional>
#include <set>

namespace xilinx {
namespace AIEX {

void getHardwareStridesWraps(const AIE::AIETargetModel &targetModel,
                             mlir::Operation *op, int tileCol, int tileRow,
                             mlir::BaseMemRefType referencedBufType,
                             llvm::SmallVector<int64_t, 4> inputSizes,
                             llvm::SmallVector<int64_t, 4> inputStrides,
                             llvm::SmallVector<int64_t, 4> &sizes,
                             llvm::SmallVector<int64_t, 4> &strides);
mlir::LogicalResult
verifyStridesWraps(mlir::Operation *forOp,
                   llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                   mlir::BaseMemRefType referencedBufType, int tileCol,
                   int tileRow, llvm::SmallVector<int64_t, 4> inputSizes,
                   llvm::SmallVector<int64_t, 4> inputStrides,
                   llvm::SmallVector<int64_t, 4> hardwareSizes,
                   llvm::SmallVector<int64_t, 4> hardwareStrides,
                   bool skipTransformationChecks = false);
bool isLinearTransfer(llvm::ArrayRef<int64_t> sizes,
                      llvm::ArrayRef<int64_t> strides);

// Returns true when sizes/strides (innermost-first, same convention as
// NpuDmaMemcpyNdOp) describe a contiguous row-major scan:
//   strides[0] == 1
//   for i in 1..2: if sizes[i] > 1 then strides[i] == product of sizes[0..i-1]
// The repeat dimension (index 3) is excluded.
// Size-1 dimensions are allowed to carry any stride value because that stride
// is never applied during the transfer (the loop runs only once).
// This is the vector-form counterpart of AIE::isContiguousBDTransfer.
bool isContiguousTransfer(llvm::ArrayRef<int64_t> sizes,
                          llvm::ArrayRef<int64_t> strides);

// Whether the DMA lowerings encode the BD in linear mode (no ND wrap limits):
// a linear transfer, or a contiguous one on a shim NOC tile. Innermost first;
// five entries are taken as [d0, d1, d2, d3, iteration]
// (isLinearModeD3Transfer).
bool isLinearModeTransfer(const AIE::AIETargetModel &targetModel, int col,
                          int row, llvm::ArrayRef<int64_t> sizes,
                          llvm::ArrayRef<int64_t> strides);

// isLinearModeTransfer for [d0, d1, d2, d3, iteration] where the BD has a d3:
// a contiguous scan of all four on a shim NOC tile.
bool isLinearModeD3Transfer(const AIE::AIETargetModel &targetModel, int col,
                            int row, llvm::ArrayRef<int64_t> sizes,
                            llvm::ArrayRef<int64_t> strides);

// Folds an SSA value to a compile-time uint32_t if it is a constant integer,
// otherwise returns nullopt. Used by ops whose operands carry
// compile-time-known values in the static lowering path.
std::optional<uint32_t> getConstantIntOperand(mlir::Value v);
std::optional<uint64_t> getConstantInt64Operand(mlir::Value v);

// Materializes a 32-bit integer constant. The inverse of getConstantIntOperand:
// used when lowering passes feed a compile-time-known value into an npu op
// whose operand is an SSA i32. The bit pattern (including high-bit values such
// as 0x80000000) is preserved.
mlir::Value createConstantI32(mlir::OpBuilder &builder, mlir::Location loc,
                              uint32_t value);

// Materializes an address_patch `arg_plus` offset as the narrowest constant
// that holds it: i32 while the value fits, i64 beyond that. aie-codegen carries
// the field as u64, so truncating a wider offset mis-addresses the buffer.
mlir::Value createConstantArgPlus(mlir::OpBuilder &builder, mlir::Location loc,
                                  uint64_t value);

// The first `aie.dma_start` or `aie.dma` in one of `device`'s shim DMAs, which
// starts a channel teardown cannot stop, or null.
mlir::Operation *findShimDmaStart(AIE::DeviceOp device);

// The assigned controller_id of each tile of `device` that has one, which the
// control packets to that tile route by.
llvm::DenseMap<AIE::TileID, AIE::PacketInfoAttr>
controllerIdsOf(AIE::DeviceOp device);

struct ControlPacketMulticast {
  AIE::ShimDMAAllocationOp allocation;
  uint32_t packetId;
  mlir::ArrayAttr tiles;
};

mlir::FailureOr<llvm::SmallVector<ControlPacketMulticast>>
controlPacketMulticasts(mlir::ModuleOp module,
                        mlir::FlatSymbolRefAttr reference);

// A BD id a static DMA takes, with its channel if already known.
struct StaticBd {
  std::optional<std::pair<int, AIE::DMAChannelDir>> channel;
  uint32_t id;
};

// The buffer descriptor ids the static DMAs of `devices` take on `tile`.
llvm::SmallVector<StaticBd> staticBdIds(llvm::ArrayRef<AIE::DeviceOp> devices,
                                        AIE::TileID tile);

} // namespace AIEX
} // namespace xilinx

#endif
