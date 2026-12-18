//===- AIESplitLongRepeats.cpp ----------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A queue push carries its repeat count in a narrow field, but a task start may
// ask for more. This pass issues such a start as several starts of the same
// task, so that every start after it is exactly one push.
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/AIEUtils.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h"
#include "aie/Dialect/AIEX/Utils/DmaQueueModel.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Pass/Pass.h"

namespace xilinx::AIEX {
#define GEN_PASS_DEF_AIESPLITLONGREPEATS
#include "aie/Dialect/AIEX/Transforms/AIEXPasses.h.inc"
} // namespace xilinx::AIEX

using namespace mlir;
using namespace xilinx;
using namespace xilinx::AIEX;

namespace {

struct AIESplitLongRepeatsPass
    : xilinx::AIEX::impl::AIESplitLongRepeatsBase<AIESplitLongRepeatsPass> {
  void runOnOperation() override {
    AIE::DeviceOp device = getOperation();
    const AIE::AIETargetModel &tm = device.getTargetModel();
    uint32_t maxRepeat = tm.getMaxRepeatCount();
    // Without a pollable occupancy register no push can wait for a free slot.
    bool pollable = tm.getDmaTaskQueueSizeMask() != 0;
    // A target without a repeat field has nothing to split into; its push
    // verifier reports the count instead.
    if (maxRepeat == 0)
      return;
    SmallVector<DMAStartTaskOp> starts;
    device.walk([&](DMAStartTaskOp start) { starts.push_back(start); });
    for (DMAStartTaskOp start : starts) {
      // A start's own count needs no configure. Otherwise the count is the
      // task's, read through any control flow that carries the task.
      std::optional<int64_t> rc;
      if (start.hasRepeatParameter()) {
        // The task's count is the parameter's maximum, and the host's value
        // reaches the queue as one push.
        DMAConfigureTaskOp cfg = start.getTaskOp();
        if (cfg && cfg.getRepeatCount() > maxRepeat) {
          start.emitOpError("takes its repeat count from a scratchpad "
                            "parameter, which reaches one queue push, but its "
                            "task's repeat count, the parameter's maximum, is ")
              << cfg.getRepeatCount() << ", past the target's " << maxRepeat;
          return signalPassFailure();
        }
        continue;
      }
      if (std::optional<uint32_t> own = start.getRepeatCount()) {
        rc = *own;
      } else if (Value ownVal = start.getRepeatCountVal()) {
        rc = getConstantIntValue(ownVal);
      } else {
        DMAConfigureTaskOp cfg = start.getTaskOp();
        if (!cfg)
          cfg = getUniqueReachableConfigure(start.getTask());
        if (!cfg)
          continue;
        rc = getConstantIntValue(start.getPushRepeatCount(cfg));
      }
      if (!rc || *rc <= maxRepeat)
        continue;
      int64_t pushes = (*rc + maxRepeat + 1) / (maxRepeat + 1);
      if (pushes > static_cast<int64_t>(maxPushes)) {
        start.emitOpError("repeat count ")
            << *rc << " needs " << pushes
            << " queue pushes, more than max-pushes (" << maxPushes.getValue()
            << ")";
        return signalPassFailure();
      }
      // The pushes go to the task's channel, whose queue depth is its own.
      int64_t queueDepth = tm.getDmaTaskQueueDepth();
      DMAConfigureTaskOp cfg = start.getTaskOp();
      if (!cfg)
        cfg = getUniqueReachableConfigure(start.getTask());
      if (cfg && cfg.tryGetTileOp())
        queueDepth = DmaQueueModel::depthOf(tm, DmaQueueModel::keyOf(cfg));
      if (queueDepth > 0 && pushes > queueDepth) {
        InFlightDiagnostic warning =
            start.emitWarning("repeat count ")
            << *rc << " needs " << pushes << " queue pushes, more than the "
            << queueDepth << " the channel's queue holds, ";
        if (pollable)
          warning << "so the sequence waits for this channel to drain before "
                     "going on. A transfer this one waits on must be started "
                     "before it, or the wait never ends.";
        else
          warning << "and this target reports no pollable task-queue "
                     "occupancy register for the sequence to wait on. A push "
                     "onto a full queue is dropped by hardware and its "
                     "transfer never runs.";
      }
      // Leading starts withhold the token, so an await on the task still
      // returns only after the last pass.
      OpBuilder b(start);
      int64_t runs = *rc + 1;
      for (; runs > maxRepeat + 1; runs -= maxRepeat + 1)
        DMAStartTaskOp::create(b, start.getLoc(), start.getTask(),
                               b.getI32IntegerAttr(maxRepeat),
                               /*repeat_count_val=*/nullptr,
                               /*no_token=*/b.getUnitAttr(),
                               /*repeat_parameter=*/nullptr,
                               /*repeat_state_table_idx=*/nullptr);
      start.setRepeatCountAttr(b.getI32IntegerAttr(runs - 1));
      start.getRepeatCountValMutable().clear();
    }
  }
};

} // namespace

std::unique_ptr<mlir::OperationPass<AIE::DeviceOp>>
xilinx::AIEX::createAIESplitLongRepeatsPass() {
  return std::make_unique<AIESplitLongRepeatsPass>();
}
