//===- AIEPacketIdSpace.h ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_TRANSFORMS_AIEPACKETIDSPACE_H
#define AIE_DIALECT_AIE_TRANSFORMS_AIEPACKETIDSPACE_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace xilinx::AIE {

/// Disjoint packet-id traffic domains:
/// - `Token`: `Control32 -> Controller32` task-complete routes. A route whose
///   sources are all `Control32` may also feed a data port.
/// - `Trace`: `Trace`/`Trace32` sources, `DMATrace` sinks, and explicit
///   `aie.trace.packet` ops.
/// - `Data`: all other concrete-endpoint flows, pinned `aie.route`, and
///   pinned `aie.objectfifo`.
/// Not checked: `TileControl` packets (they use the controller-id scheme).
enum class PacketIdDomain : uint8_t { Token, Trace, Data };

/// Returns all ids in `[0, maxId]` matched by `flow` (exact or masked).
llvm::SmallVector<int> matchedPacketIds(PacketFlowOp flow, int maxId);

/// Rejects mixed-domain flows and cross-domain id reuse across `device`. For
/// each id it follows wires, first-match packet rules, circuits and shim muxes
/// from each concrete source. Known limit: a masked rule on a concrete port,
/// or a masked rule into `DMATrace`, claims no id, as its source may never
/// send them.
mlir::LogicalResult verifyPacketIdDomains(DeviceOp device);

/// The packet ids a device has already spoken for. Every switchbox rule on a
/// stream matches on the id, so two flows sharing one is a routing hazard, and
/// whoever hands out fresh ids reads this first. It counts every holder,
/// whatever stage the design is at: every id an `aie.packet_flow` or an
/// `aie.packet_rules` rule matches (a whole cube if masked), the pinned header
/// of an `aie.route` or of an `aie.objectfifo` not yet split, and an
/// `aie.trace.packet` with an id.
class PacketIdSpace {
public:
  /// Controller ids are taken when the device carries
  /// aie.reserve_controller_packet_ids or `reserveControllerIds` is set.
  explicit PacketIdSpace(DeviceOp device, bool reserveControllerIds = false);

  /// The largest id the target's header field holds.
  int maxId() const { return max; }

  bool isTaken(int id) const {
    return taken.contains(id) || reserved.contains(id);
  }
  /// Whether something other than the controller-id reservation holds `id`.
  /// The reservation, and the rules of an imported control overlay, set each
  /// tile's controller id aside for that tile's own control traffic, which
  /// may still use it.
  bool isHeld(int id) const { return taken.contains(id); }
  void take(int id) { taken.insert(id); }

  /// Takes and returns the lowest free id at or above `from`, or nothing when
  /// the field is exhausted.
  std::optional<int> takeLowestFrom(int from = 0);

private:
  llvm::SmallDenseSet<int> taken;
  // Controller ids the reservation alone holds.
  llvm::SmallDenseSet<int> reserved;
  int max;
};

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIEPACKETIDSPACE_H
