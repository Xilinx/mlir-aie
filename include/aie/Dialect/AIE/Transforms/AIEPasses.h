//===- AIEPasses.h ----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2021-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_PASSES_H
#define AIE_PASSES_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPlacer.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

namespace xilinx::AIE {
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEAnnotateShimSharingPass();

/// Discardable attribute set by `--aie-objectfifo-lower-cores` on `scf.for`
/// and forever `scf.while` loops containing ObjectFifo accesses -- the loop
/// unroll factor (the least common multiple of the depths of the objectFifos
/// accessed within the loop) consumed by the `AIEObjectFifoUnroll` pass.
inline constexpr llvm::StringLiteral kObjectFifoUnrollHintAttrName =
    "aie.unroll_hint";

/// Discardable attribute set by `--aie-objectfifo-lower-cores` on the rank-0
/// `memref.alloca`s that hold a core's objects of an objectFifo in rotation
/// order. The `AIEObjectFifoUnroll` pass promotes them to SSA on each core
/// where every object then folds to its buffer. Otherwise they stay in memory,
/// so that LLVM's SROA carries only the buffer pointer around the loop rather
/// than the whole memref descriptor.
inline constexpr llvm::StringLiteral kObjectFifoObjectSlotAttrName =
    "aie.objectfifo.object_slot";

/// How `--aie-objectfifo-allocate` says a pool's buffers fit no memory its
/// users reach; the diagnostic's symbol argument names the pool's objectFIFO,
/// nested in its device.
inline constexpr llvm::StringLiteral kNoBufferRoom =
    "could not place buffers in accessible memory with available capacity";
/// The note on it giving the pool's bytes, then the bytes of all the memory
/// its buffers may take: its tile's, or its mem tile's and the neighbours'
/// every user reaches.
inline constexpr llvm::StringLiteral kPoolBytesNote = "the pool takes ";
/// The note on "could not place locks within tile lock capacity" giving the
/// tile's lower bound: the locks no assignment can move off it, then its
/// capacity, then the pinned locks and those in pools only it can hold.
inline constexpr llvm::StringLiteral kLockBoundNote =
    "locks that cannot leave this tile: ";
/// The note on it naming, as its symbol arguments, the mem tile pools channel
/// turns walked whole: one buffer each, where the SA placer counts objects.
inline constexpr llvm::StringLiteral kTurnWalkedNote =
    "channel turns walked these objectFIFOs' mem tile pools whole: ";

/// How `--aie-assign-buffer-addresses` says a buffer fits no tile memory left,
/// and the note it adds, at the core, when a core on that tile keeps its own
/// sections there; the note's symbol argument names the core's device.
inline constexpr llvm::StringLiteral kNoTileRoom = "could not be placed: ";
inline constexpr llvm::StringLiteral kCoreSectionsNote =
    "this core keeps its own sections in ";

/// Whether `whileOp` repeats forever: its condition is a constant true, and its
/// condition region does nothing but forward its arguments to the body. This is
/// how IRON's `Worker` writes a core that runs until reconfiguration. Such a
/// loop can be unrolled by repeating its body.
bool isForeverLoop(mlir::scf::WhileOp whileOp);

/// Whether `forOp` counts from 0 to INT64_MAX in steps of 1 and never reads its
/// induction variable. INT64_MAX iterations never finish, so the loop repeats
/// forever; a smaller bound such as 2^32-1 can be reached.
bool isForeverForLoop(mlir::scf::ForOp forOp);

/// Replace `forOp`, which `isForeverForLoop` accepts, with an `scf.while` that
/// `isForeverLoop` accepts and that carries the same values.
mlir::scf::WhileOp replaceWithForeverLoop(mlir::scf::ForOp forOp);

/// Whether `op` is a loop that objectFifo lowering unrolls by the rotation
/// period of the objectFifos accessed in it: an `scf.for`, or an `scf.while`
/// that repeats forever.
bool isObjectFifoLoop(mlir::Operation *op);

/// The innermost loop around `op` that `isObjectFifoLoop` accepts, or null.
mlir::Operation *getObjectFifoLoopParent(mlir::Operation *op);

#define GEN_PASS_DECL
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>> createAIEPlaceTilesPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEPlaceTilesPass(const AIEPlaceTilesOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEPrepareBuffersPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignBufferAddressesPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignBufferAddressesPass(
    const AIEAssignBufferAddressesOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignCoreLinkFilesPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEAssignLockIDsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIENormalizeDmaBdDimsPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIECanonicalizeDevicePass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIECoreToStandardPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIECoreToStandardPass(const AIECoreToStandardOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIELowerCoreIssuedConfigurationPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoInsertCoreQueuePushesPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoInsertCoreQueuePushesPass(
    const AIEObjectFifoInsertCoreQueuePushesOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEFindFlowsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIESplitFlowViasPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIELocalizeLocksPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIENormalizeAddressSpacesPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>> createAIERouteFlowsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEVectorToPointerLoopsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEVectorTransferLoweringPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEHoistVectorTransferPointersPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIECoreIntRangeNarrowingPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEPathfinderPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEPathfinderPass(const AIERoutePathfinderFlowsOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEPathfinderPass(const AIERoutePathfinderFlowsOptions &options,
                        llvm::ArrayRef<std::pair<TileID, Port>> avoidedPorts);
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEObjectFifoUnrollPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoUnrollPass(const AIEObjectFifoUnrollOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEObjectFifoSplitPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEObjectFifoVerifyPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEAssignPacketIdsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignPacketIdsPass(bool packetSwitched,
                             bool reserveControllerPacketIds = false);
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoAllocatePass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoLowerDMAsPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIECheckAgainstImagePass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIECheckAgainstImagePass(const AIECheckAgainstImageOptions &options);
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoLowerCoresPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoErasePoolsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIELowerCascadeFlowsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignBufferDescriptorIDsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEObjectFifoLivenessPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEImportOverlayPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEGenerateColumnControlOverlayPass();
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEGenerateColumnControlOverlayPass(
    const AIEGenerateColumnControlOverlayOptions &options);
bool getsColumnControlOverlay(DeviceOp device, bool configuration);
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEAssignTileCtrlIDsPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIEAssignTaskCompleteTokenRoutesPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIETraceToConfigPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>>
createAIETraceRegPackWritesPass();
std::unique_ptr<mlir::OperationPass<DeviceOp>> createAIEInsertTraceFlowsPass();

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "aie/Dialect/AIE/Transforms/AIEPasses.h.inc"

/// Adds the passes of `aie-objectFifo-stateful-transform` to `pm`, which
/// anchors on DeviceOp.
void addObjectFifoLoweringPasses(mlir::OpPassManager &pm, bool packetSwitched,
                                 bool skipVerify,
                                 bool reserveControllerPacketIds = false,
                                 bool checkQueueSpace = true);

/// Register `aie-objectFifo-stateful-transform` as a pipeline over the passes
/// that lower `aie.objectfifo`.
void registerAIEObjectFifoPipeline();

} // namespace xilinx::AIE

#endif // AIE_PASSES_H
