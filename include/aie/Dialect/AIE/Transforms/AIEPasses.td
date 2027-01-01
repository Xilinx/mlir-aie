//===- AIEPasses.td ----------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_PASSES
#define AIE_PASSES

include "mlir/Pass/PassBase.td"

def AIEAssignCoreLinkFiles : Pass<"aie-assign-core-link-files", "DeviceOp"> {
  let summary =
      "Infer per-core link_files/link_merge_files from func-level link_with";
  let description = [{
    Walks each aie.core and collects the external artifacts it needs by
    tracing func.call edges -- from the core, and on through the bodies of
    the functions defined in the device that it calls -- to func.func
    declarations that carry a "link_with" string attribute.

    Each artifact is routed by its optional "link_with_mode" attribute:

      * no "link_with_mode"      -> the CoreOp's "link_files"
      * "link_with_mode" = "merge" -> the CoreOp's "link_merge_files"

    Both attributes are StrArrayAttrs and may coexist on one core.  "merge"
    is currently the only supported mode; any other value, or a
    "link_with_mode" without a "link_with", is an error.

    Only direct calls (func.call) are resolved.  Indirect calls
    (func.call_indirect) inside a core body emit a warning and are not
    resolved; add a direct func.call to the required func.func declaration
    so the pass can trace the dependency.

    Core-level "link_with" (deprecated) is also migrated: its value is
    folded into "link_files" -- it has no way to request a mode -- and the
    attribute is removed from the CoreOp.

    func.func declarations that carry "link_with" but are never called from
    any core emit a warning; their artifacts will not appear in any core's
    list.

    The pass rejects a device in which one artifact is merged by
    one core and object-linked by another.  aiecc's unified mode compiles
    all cores of a device from a single llvm-linked module, so such an
    artifact would have its symbols defined twice.
  }];

  let constructor = "xilinx::AIE::createAIEAssignCoreLinkFilesPass()";
  let dependentDialects = ["mlir::func::FuncDialect", "xilinx::AIE::AIEDialect",
  ];
}

def AIEPlaceTiles : Pass<"aie-place-tiles", "mlir::ModuleOp"> {
  let summary = "Place logical tiles onto physical AIE tiles";
  let description = [{
    The sequential placer maps cores column-major and FIFO-connected Shim/Mem
    tiles nearby, allowing multiple logical tiles per physical tile.
    It checks DMA demand, and among tiles with the DMA channels it prefers one
    whose North/South stream ports still fit the merged ObjectFifos and, for a
    Shim tile, whose buffer descriptors still fit the runtime-sequence tasks
    live at once. Memory, locks and spill-dependent channel eligibility are
    checked by `aie-objectfifo-allocate` after splitting. Allocation failures
    do not trigger re-placement or undo merges. When no shim tile has a channel
    left, shim ends the runtime sequences never have in flight together count
    once, as allocation will share their channel.

    Logical tiles are taken shims first, then MemTiles, then cores, and
    within those in an order set by the design's structure (what each tile's
    ops are and connect to) rather than op order or symbol names, so a design
    declared in another order or under other names is placed alike. Logical
    tiles whose flows name the same DMA channel by index never share a
    physical tile.

    The pass places a module's devices one after another, so a device's
    placement may read the devices placed before it (a control overlay's
    channels). They go in an order set by each device's structure, not module
    order or names; devices alike in structure keep module order, which then
    only decides which of two indistinguishable devices goes first.
  }];

  let constructor = "xilinx::AIE::createAIEPlaceTilesPass()";

  let dependentDialects = ["xilinx::AIE::AIEDialect"];

  let options =
      [Option<"clPlacerType", "placer", "enum xilinx::AIE::PlacerType",
              /*default=*/"xilinx::AIE::PlacerType::SequentialPlacer",
              "Placement algorithm to use (default: sequential_placer)",
              "llvm::cl::values("
              "clEnumValN(xilinx::AIE::PlacerType::SequentialPlacer, "
              "\"sequential_placer\", \"Sequential column-major placement\"), "
              "clEnumValN(xilinx::AIE::PlacerType::SAPlacer, "
              "\"sa_placer\", \"Simulated annealing placement\"))">,
       Option<"clCoresPerCol", "cores-per-col", "int",
              /*default=*/"-1",
              "Limit number of cores per column (-1 = no limit). "
              "Spreads cores across columns for better trace packet routing.">,
       Option<"clMergeLogicalTiles", "merge-logical-tiles", "bool",
              /*default=*/"true",
              "When true (default), allow multiple non-core (ShimNOCTile / "
              "MemTile) aie.logical_tile ops to share one physical aie.tile "
              "if combined DMA channel demand fits. When false, each non-core "
              "aie.logical_tile is pinned to its own physical tile. CoreTile "
              "placement is unaffected.">,
       Option<
           "clSpreadUnanchoredTiles", "spread-unanchored-tiles", "bool",
           /*default=*/"true",
           "When true (default), a non-core aie.logical_tile with no CoreTile "
           "peers to derive a routing centroid from is ranked by current DMA "
           "load rather than by distance to column 0. Affects only designs "
           "with no core anchors (e.g. pure DMA passthrough); CoreTile "
           "placement and anchored non-core placement are unaffected.">,
       Option<"clSASeed", "sa-seed", "int",
              /*default=*/"1",
              "Random seed for SA placer (0 = non-deterministic).">,
       Option<"clSAEffort", "sa-effort", "double",
              /*default=*/"1.0",
              "Scales the SA placer's moves per temperature step and its "
              "greedy tail. Below 1.0 trades placement cost for compile "
              "time.">,
       ListOption<"clSAWalkedFifos", "sa-walked-fifos", "std::string",
                  "ObjectFIFOs whose mem tile pools the SA placer counts as "
                  "walked whole, one buffer each, as allocation lays out "
                  "the pools a turn-sharing walk takes, as "
                  "@<device>::@<fifo> (MLIR symbol references, quoted where "
                  "a name needs it)">,
       ListOption<"clSACoreDataSizes", "sa-core-data-sizes", "std::string",
                  "Bytes the SA placer reserves for a core's own sections, "
                  "as @<device>:<core>=<bytes>[@<align>], <core> counting the "
                  "device's aie.core ops in order and <align> the alignment "
                  "the sections start at (1 when absent). A "
                  "core's declared data_size or measured_data_size still "
                  "wins">,
       Option<"clPlacementBudget", "placement-budget", "int64_t",
              /*default=*/"::xilinx::AIE::kDefaultPlacementBudget",
              "Search budget per tile; the SA uses it to lay out core tiles "
              "as aie-assign-buffer-addresses will.">,
       Option<"clCtrlPktOverlay", "ctrl-pkt-overlay", "bool",
              /*default=*/"false",
              "Reserve on each shim the MM2S channel the configuration "
              "overlay of aie-generate-column-control-overlay will take">,
       Option<"clCtrlPktOverlayAdaptive", "ctrl-pkt-overlay-adaptive", "bool",
              /*default=*/"true",
              "With ctrl-pkt-overlay, where the overlay's MM2S channel goes, "
              "as aie-generate-column-control-overlay's adaptive option "
              "says: on, any channel no circuit holds; off, channel 0">,
       Option<"clPacketSwObjectFifos", "packet-sw-objFifos", "bool",
              /*default=*/"false",
              "Count every route that asks for no packet header as packet "
              "switched, as aie-assign-packet-ids' packet-sw-objFifos makes "
              "it">];

  let statistics = [Statistic<"saFinalCost", "sa-final-cost",
                              "SA placer cost of the placement it kept">,
                    Statistic<"saLockGroups", "sa-lock-groups",
                              "Lock groups the SA counts on the placement it "
                              "kept">,
                    Statistic<"saLockPenalty", "sa-lock-penalty",
                              "SA lock penalty of the placement it kept">,
                    Statistic<"saLockStopped", "sa-lock-stopped",
                              "Devices whose kept placement's lock packing "
                              "search stopped before it decided">,
  ];
}

def AIEPrepareBuffers : Pass<"aie-prepare-buffers", "DeviceOp"> {
  let summary = "Check buffer placement and give every buffer a name";
  let description = [{
    Settles everything about a buffer that the core compilation depends on,
    except the buffer's address.

    A buffer's name becomes a symbol in the core's object, so the name must
    exist before the core is lowered. This pass names every unnamed buffer and
    checks buffer placement, which rejects a malformed design before any core
    is compiled.

  }];

  let constructor = "xilinx::AIE::createAIEPrepareBuffersPass()";
}

def AIEAssignBufferAddresses : Pass<"aie-assign-buffer-addresses", "DeviceOp"> {
  let summary = "Assign memory locations for buffers in each tile";
  let description = [{
    Buffers in a tile generally have an address that does not significantly
    matter in the design.  Hence, most of the time we can instantiate
    aie.buffer operations without an address.  This pass determines
    updates each aie.buffer operation without an address to have a
    well-defined address.  This enables later passes to have a
    consistent view of the memory map of a system.

    A core that declares `data_size` also gets an aie.buffer marked `core_data`,
    covering the bytes its own .data, .rodata and .bss occupy. The pass places
    that buffer with the rest, and AIETargetLdScript emits its extent as the
    `data` MEMORY region of the core's linker script.
  }];

  let constructor = "xilinx::AIE::createAIEAssignBufferAddressesPass()";

  let options = [Option<"clPlacementBudget", "placement-budget", "int64_t",
                        /*default=*/"::xilinx::AIE::kDefaultPlacementBudget",
                        "Placements each search, ranked then exhaustive, may "
                        "try per tile before it gives up. A node count rather "
                        "than a time limit, so a build stays reproducible; "
                        "raise it for a tile that reports hitting it.">];

  // Placement is a bounded search. A change that degrades it without breaking
  // it outright moves these rather than failing anything, so they are worth
  // watching: see --mlir-pass-statistics.
  let statistics =
      [Statistic<"numTilesSearched", "tiles-needing-search",
                 "Tiles where the first ranked placement did not work out">,
       Statistic<"numBacktracks", "backtracks",
                 "Placements undone and retried">,
       Statistic<"numBudgetExhausted", "budget-exhausted",
                 "Tiles abandoned at the placement budget">,
       Statistic<"numTilesCompacted", "tiles-compacted",
                 "Tiles only the exhaustive search could place">,
  ];
}

def AIENormalizeDmaBdDims : Pass<"aie-normalize-dma-bd-dims", "DeviceOp"> {
  let summary = "Strip degenerate dimensions from DMA BD descriptors.";
  let description = [{
    Removes size-1 dimensions from `aie.dma_bd` ops whose strides never
    take effect.  After stripping, if the remaining dimensions describe a
    contiguous row-major access, the BD is flattened to a single linear
    transfer.
  }];

  let constructor = "xilinx::AIE::createAIENormalizeDmaBdDimsPass()";
}

def AIEAssignLockIDs : Pass<"aie-assign-lock-ids", "DeviceOp"> {
  let summary = "Assigns the lockIDs of locks that do not have IDs.";
  let description = [{
    Assigns the lockIDs of locks that do not have IDs.
  }];

  let constructor = "xilinx::AIE::createAIEAssignLockIDsPass()";
}

def AIECanonicalizeDevice : Pass<"aie-canonicalize-device", "mlir::ModuleOp"> {
  let summary = "Canonicalize Designs to include a toplevel device";
  let description = [{
    This pass inserts a toplevel device operation in designs that do not have one.
    This allows us to support backwards compatability for older models targetting the VC1902
    device without explicit device operations.
  }];

  let constructor = "xilinx::AIE::createAIECanonicalizeDevicePass()";
}

def AIELowerCoreIssuedConfiguration
    : Pass<"aie-lower-core-issued-configuration", "xilinx::AIE::DeviceOp"> {
  let summary = "Lower core-issued DMA queue operations to register accesses";
  let description = [{
    Lowers device/tile configuration instructions issued from within a core.

    Concretely, lowers `aie.dma_push_queue` to register writes and
    `aie.dma_poll_for_queue_space` to a loop that reads the DMA queue status.
    The accesses execute on the core and address registers on its own tile
    through the processor bus. The pass sets `processor_bus` on each affected
    `aie.core` so device configuration enables the bus before core startup.
  }];
  let constructor = "xilinx::AIE::createAIELowerCoreIssuedConfigurationPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "mlir::LLVM::LLVMDialect"];
}

def AIEObjectFifoInsertCoreQueuePushes
    : Pass<"aie-objectfifo-insert-core-queue-pushes", "xilinx::AIE::DeviceOp"> {
  let summary =
      "Insert core-issued tasks to replenish out-of-order receive queues";
  let description = [{
    An out-of-order S2MM task accepts a finite number of objects. For FIFOs
    without `iter_count`, this pass inserts additional tasks so reception can
    continue beyond the tasks submitted during device configuration.

    After channel allocation, the pass creates a runtime counter for each
    receiving channel used by a core. Consumer releases decrement that
    counter across all FIFOs sharing the channel. The first release submits
    an additional task; subsequent pushes occur once per
    `getMaxRepeatCount() + 1` released objects (256 on current supported
    targets). A release of multiple objects carries any excess into the next
    counter interval. Each pushed task accepts that same number of objects.

    With `check-queue-space=true`, a queue-space poll precedes each push unless
    the corresponding release has `assume_queue_space`. The program must still
    avoid circular waits between core synchronization
    and DMA progress; polling only prevents task-queue overflow.
  }];
  let options = [Option<"checkQueueSpace", "check-queue-space", "bool",
                        /*default=*/"true",
                        "Wait for room on the task queue before each push.">];
  let constructor =
      "xilinx::AIE::createAIEObjectFifoInsertCoreQueuePushesPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect"];
}

def AIECoreToStandard : Pass<"aie-standard-lowering", "mlir::ModuleOp"> {
  let summary = "Lowering operations in AIE cores' regions to Standard";
  let description = [{

    Outline code inside AIE.core operations into the llvm dialect.
    BufferOp operations are converted to a GlobalMemrefOp and references to
    those buffers are converted to GetGlobalMemrefOp.  Other AIE operations
    inside the cores are generally lowered to appropriate function intrinsics.
    Other AIE operations (e.g. CoreOp, TileOp, LockOp) outside the core are removed.

    Use `tilecol` and `tilerow` to export a single core.

    On AIE4, the pass initializes rounding, saturation and floating-point
    mode registers at core entry. See `aie.core` for the defaults and how
    to override them with `aie4.modes`.
  }];
  let options =
      [Option<"deviceName", "device", "std::string", /*default=*/"\"\"",
              "Device to generate code for">,
       Option<"tileCol", "tilecol", "unsigned",
              /*default=*/"-1", "X coordinate of tile to generate code for">,
       Option<"tileRow", "tilerow", "unsigned",
              /*default=*/"-1", "Y coordinate of tile to generate code for">];

  let constructor = "xilinx::AIE::createAIECoreToStandardPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
  ];
}

def AIELocalizeLocks : Pass<"aie-localize-locks", "DeviceOp"> {
  let summary = "Convert global locks to a core-relative index";
  let description = [{
    An individual lock can be referenced by 4 different AIE cores.  However, each individual core
    accesses the lock through a different 'lock address space'.  This pass converts a lock in the
    conceptual global address space into a local index.  e.g.:
    ```
    %lock = AIE.lock(%tile, 2)
    AIE.core(%tile) {
      AIE.useLock(%lock, "Acquire", 1)
    }
    ```
    becomes
    ```
    AIE.core(%tile) {
      %lockindex = arith.constant ? : index
      AIE.useLock(%lockindex, "Acquire", 1)
    }
    ```
  }];

  let constructor = "xilinx::AIE::createAIELocalizeLocksPass()";
}

def AIEAssignBufferDescriptorIDs : Pass<"aie-assign-bd-ids", "DeviceOp"> {
  let summary = "Assign bd ids to aie.dma_bd ops.";
  let constructor = "xilinx::AIE::createAIEAssignBufferDescriptorIDsPass()";
}

def AIEObjectFifoLiveness : Pass<"aie-objectfifo-liveness", "DeviceOp"> {
  let summary =
      "Flag a specific under-buffered coupled-multicast objectFIFO "
      "class that hangs at runtime (not a general deadlock detector).";
  let description = [{
    A coupled multicast (broadcast) objectFIFO whose consumers back-pressure the
    producer forms a dependency cycle. When the producer must re-acquire a slot
    on a later trip (replay, repeat_count >= 2) while the prior trip's tokens are
    still outstanding, the round-trip slack (2 * depth) can be smaller than the
    number of outstanding tokens demanded by the coupled fan-out
    (array_fan * trip_count). That is a static, structural deadlock: the IR
    compiles clean and then hangs the array at runtime.

    This pass builds the objectFIFO data + back-pressure dependency graph, finds
    cyclic strongly-connected components (Tarjan), and applies the validated SDF
    model PER coupled-multicast group (grouped by name base). Each group is
    scoped independently so an unrelated cycle elsewhere in the device cannot
    inflate its demand:

      demand   = array_fan * T          (array_fan = the group's multicast
                                          fan-out, summed across the SCCs it
                                          spans; T = max repeat_count among the
                                          fifos in those SCCs)
      slack    = 2 * depth              (depth = min depth in the group)
      DEADLOCK iff  T >= 2  AND  depth > 0  AND  demand > slack

    The T >= 2 replay guard avoids false positives on single-trip broadcasts.
    The analysis is sound for this static SDF class and conservative elsewhere
    (it never errors outside a proven cyclic under-buffered multicast); it does
    not claim to catch other deadlock classes.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoLivenessPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIENormalizeAddressSpaces
    : Pass<"aie-normalize-address-spaces", "DeviceOp"> {
  let summary = "Remove non-default address spaces";
  let description = [{
    Early in the flow, it is convenient to represent multiple memories using different
    address spaces.  However, after outlining code for AIE engines, the core itself only
    has access to a single address space.  To avoid confusion, this pass normalizes
    any address spaces remaining in the code, converting them to the default address
    space.
  }];

  let constructor = "xilinx::AIE::createAIENormalizeAddressSpacesPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
  ];
}

def AIERoutePathfinderFlows : Pass<"aie-create-pathfinder-flows", "DeviceOp"> {
  let summary =
      "Route aie.flow and aie.packetflow operations through switchboxes";
  let description = [{
    Uses Pathfinder congestion-aware algorithm.
    Each aie.flow is replaced with aie.connect operation.
    Each aie.packetflow is replace with the set of aie.amsel, aie.masterset
    and aie.packet_rules operations.

    An arbiter holds its grant until end of packet, so two slave ports sharing
    one arbiter serialize even on different master ports. A switchbox with
    more packet master ports than arbiters first turns packet hops that alone
    use both their ports into aie.connect, which passes the header through to
    the next switchbox and needs no arbiter. Where master ports still have to
    share, amsel allocation keeps apart the flows that can deadlock, judged
    from the design's locks, streams, BD lengths and runtime waits. Where a
    routing leaves no such allocation, the router routes the flows involved
    elsewhere. If flows that can deadlock pairwise must take more arbiters at
    some switchbox than it has, whatever the routing, or no routing keeps them
    apart, the pass fails and names the flows and what it assumed about them.
    It also fails where flows can deadlock however they are routed, as one
    source or receiver orders them, or where packet flows into receivers they
    share hold arbiters in a cycle no routing found breaks, unless
    allow-deadlock-prone is set, which only warns of those.

    This reads buffer descriptor lengths from the DMA bodies (aie.mem,
    aie.memtile_dma, aie.shim_dma), so run the pass after those exist. A
    channel with no body here is assumed to wait on anything on its tile, and
    a flow whose volume is unknown to overrun its receiver.
  }];

  let constructor = "xilinx::AIE::createAIEPathfinderPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];

  let options =
      [Option<"clRouteCircuit", "route-circuit", "bool", /*default=*/"true",
              "Flag to enable aie.flow lowering.">,
       Option<"clRoutePacket", "route-packet", "bool", /*default=*/"true",
              "Flag to enable aie.packetflow lowering.">,
       Option<"clCircuitSwitchHops", "circuit-switch-hops", "bool",
              /*default=*/"true",
              "Circuit-switch exclusive packet hops at switchboxes with more "
              "packet master ports than free arbiters.">,
       Option<"clAllowDeadlockProne", "allow-deadlock-prone", "bool",
              /*default=*/"false",
              "Warn of, rather than fail on, flows that can deadlock however "
              "they are routed, and hold cycles through receivers packet "
              "flows share that no routing found avoids.">,
  ];
}

def AIEFindFlows : Pass<"aie-find-flows", "DeviceOp"> {
  let summary = "Recover flows from switchbox configuration";
  let description = [{
    Under normal circumstances, every configured aie.switchbox operation
    should contribute to describing an end-to-end flow from one point
    to another.  These flows may be circuit-switched flows (represented
    by aie.flow) or a packet-switched connection (represensted by
    aie.packetflow).  This pass is primarily used for testing automatic
    routing.

    By default every configured connection is lifted, including partial flows
    whose source or destination is a switchbox port other than a core or DMA.
    Set `keep-partial-flows=false` to restrict recovery to flows
    that begin at a core/DMA and end on a core/DMA.
  }];

  let constructor = "xilinx::AIE::createAIEFindFlowsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];

  let options =
      [Option<"clKeepPartialFlows", "keep-partial-flows", "bool",
              /*default=*/"true",
              "Also recover flows that do not start or end at a core or DMA.">,
       Option<
           "clEmitVias", "emit-vias", "bool", /*default=*/"false",
           "Emit each recovered flow with a via list pinning every switchbox "
           "hop, so the flow carries its own route and the router can skip "
           "it.">,
       Option<
           "clRemoveLifted", "remove-lifted", "bool", /*default=*/"true",
           "Remove the interconnect configuration (connects, packet rules, "
           "mastersets, amsels, wires) that was lifted into recovered flows, "
           "leaving only configuration that could not be lifted.">,
  ];
}

def AIESplitFlowVias : Pass<"aie-split-flow-vias", "DeviceOp"> {
  let summary = "Split flow operations that pin via ports into segments";
  let description = [{
    Each `aie.flow` or `aie.packet_flow` that carries a `via` list is rewritten into the
    disaggregated flows that meet on the via ports, plus a local flow at every
    via tile joining its pinned ingress and egress ports.
    A flow `A via (B : in -> eg) to C` becomes `aie.flow(A, B:in)`,
    `aie.flow(B:in, B:eg)`, and `aie.flow(B:eg, C)`. The pass elides a segment
    whose source and destination coincide, which happens when the flow already
    begins or ends on a via port. The router assigns switchbox resources to the
    resulting flows.
  }];

  let constructor = "xilinx::AIE::createAIESplitFlowViasPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];
}

def AIEVectorTransferLowering
    : Pass<"aie-vector-transfer-lowering", "DeviceOp"> {
  let summary = "Lower vector.transfer_read/write to vector.load/store for AIE";
  let description = [{
    This pass lowers vector.transfer_read operations to vector.load + vector.broadcast
    and vector.transfer_write operations to vector.store, when applicable.
    It's a wrapper for the upstream `populateVectorTransferLoweringPatterns`.
    TODO: Deprecate this pass once `populateVectorTransferLoweringPatterns` is included in
    `convert-to-llvm`.
  }];

  let constructor = "xilinx::AIE::createAIEVectorTransferLoweringPass()";
  let options = [Option<"maxTransferRank", "max-transfer-rank", "unsigned",
                        /*default=*/"-1",
                        "Maximum vector rank to lower. -1 means no limit.">,
  ];
}

def AIEVectorToPointerLoops : Pass<"aie-vector-to-pointer-loops", "DeviceOp"> {
  let summary = "Transform vector load/store loops to use ptr dialect for "
                "explicit pointer arithmetic";
  let description = [{
    This pass transforms scf.for loops containing vector.load/store operations
    with loop-carried index arguments to use ptr dialect operations.

    The transformation makes pointer increment patterns explicit to help the
    LLVM backend generate efficient post-increment addressing modes (GEP fusion).

    Example transformation:
      Before:
        scf.for iter_args(%idx = %0) {
          %v = vector.load %memref[%idx]
          %next = arith.addi %idx, %stride
          scf.yield %next
        }

      After:
        %ptr = ptr.to_ptr %memref
        %init_ptr = ptr.ptr_add %ptr, %0
        scf.for iter_args(%p = %init_ptr) {
          %m = ptr.from_ptr %p
          %v = vector.load %m[%c0]
          %next_p = ptr.ptr_add %p, %stride
          scf.yield %next_p
        }
  }];
  let constructor = "xilinx::AIE::createAIEVectorToPointerLoopsPass()";
}

def AIEHoistVectorTransferPointers
    : Pass<"aie-hoist-vector-transfer-pointers", "mlir::ModuleOp"> {
  let summary = "Hoist vector transfer pointer computations out of scf.for "
                "loops in aie.core regions";
  let description = [{
    This pass optimizes vector transfer operations inside scf.for loops by hoisting
    pointer computations. It operates on aie.core regions within aie.device operations.
    When vector transfer operations have indices that depend on the loop induction variable,
    the pass:

    1. Flattens multi-dimensional memrefs to 1D
    2. Computes a base pointer before the loop
    3. Adds the pointer as a loop iter_arg
    4. Updates the pointer by a constant stride each iteration
    5. Replaces the transfer operations to use the iter_arg pointer

    This eliminates redundant index computation and affine.apply operations within
    the loop body, replacing them with simple pointer arithmetic.

    In a loop marked `aie.share_pointers`, transfers on one buffer that advance
    by the same stride and start a constant apart share one pointer, the others
    at a constant offset from it, as a hand-written kernel addresses them. A
    loop with more such transfers than the core has pointer registers asks for
    it; unmarked loops keep a pointer per transfer.

    This pass must run before scf-to-cf conversion and before cores are outlined
    to functions, since it operates on scf.for loops within aie.core regions.
  }];

  let constructor = "xilinx::AIE::createAIEHoistVectorTransferPointersPass()";
}

def AIEAlignVectorAccesses : Pass<"aie-align-vector-accesses", "DeviceOp"> {
  let summary = "State the alignment of core vector accesses that the IR "
                "proves";
  let description = [{
    `vector.load` and `vector.store` are lowered with the element's alignment
    only, and Peano's `opt` cannot prove more in patterns common in core code,
    so llc splits the access into narrower ones. For each `vector.load` and
    `vector.store`, this pass sets the access's `alignment` to what the
    memref's base alignment and the offset prove, if that is more than it has.

    The base alignment of a buffer is what its pinned address is divisible
    by, or, without one, the alignment that `assign-buffer-addresses` places
    it at (`bufferAlignBytes`) and checks each address it chooses against, so
    the pass can run before the addresses are assigned. It is followed through
    views that keep the aligned pointer (`memref.reinterpret_cast`,
    `memref.subview` and the like), through memrefs carried by `scf.for`,
    `scf.if` and `arith.select`, and through the stack slots in which the
    object FIFO lowering keeps an object FIFO's objects and rotates them (a
    rank-0 `memref.alloca` of a memref): a slot holds the smallest alignment
    of what is stored in it, unless it escapes.

    The offset, in elements, is known modulo a power of two from the
    constants, `arith` additions, subtractions, multiplications and casts,
    `scf.for` induction variables (such as `i - 1` for `i` from 1) and
    loop-carried values it is computed from, and from the static or dynamic
    offset of the view.

    Run it before `scf.for` is lowered.
  }];

  let constructor = "xilinx::AIE::createAIEAlignVectorAccessesPass()";
}

def AIECoreIntRangeNarrowing
    : Pass<"aie-core-int-range-narrowing", "DeviceOp"> {
  let summary = "Narrow index loops and arithmetic in core code to 32 bits "
                "where integer range analysis proves it safe";
  let description = [{
    `index` lowers to `i64` on the cores, which have 32-bit registers: every
    `index` loop counter costs two registers and a carry, and every `index`
    add or compare a multi-instruction sequence. This pass runs the upstream
    `arith-int-range-narrowing` patterns over the body of each `aie.core` and
    each `func.func` in the device. Where integer range analysis proves the
    values fit, `scf.for` bounds, steps and induction variables become `i32`
    and `index` arithmetic is done in `i32`, with casts back to `index` where
    an op needs one (such as a `memref.load` index). A bound read at run time
    fits too when its type does: an `i32` loaded from one of the core's
    buffers and cast to `index`, as in IRON's `range_(buf[i])`.

    Only provably safe rewrites are made. A loop whose bounds do not fit, such
    as a `0` to `INT64_MAX` "forever" loop, or whose bounds are unknown, keeps
    its `index` counter.

    Runtime sequences are left alone. Must run before SCF-to-CF lowering,
    since loop bounds are only narrowed on `scf.for`.

    Example:
      Before:
        scf.for %i = %c0 to %c32 step %c1 {
          %v = memref.load %buf[%i] : memref<32xi32>
        }

      After:
        scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
          %idx = arith.index_castui %i : i32 to index
          %v = memref.load %buf[%idx] : memref<32xi32>
        }
  }];

  let constructor = "xilinx::AIE::createAIECoreIntRangeNarrowingPass()";
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [ListOption<"bitwidthsSupported", "int-bitwidths-supported",
                            "unsigned",
                            "Integer bitwidths to narrow to, tried in order">,
  ];
}

def AIEObjectFifoSplit : Pass<"aie-objectfifo-split", "DeviceOp"> {
  let summary = "Split objectFifos into pools and endpoints";
  let description = [{
    Replace each `aie.objectfifo` and `aie.objectfifo.link` with the buffer pools
    its objects live in and one endpoint per actor working through them.

    A fifo whose ends reach one memory module, and which asks for nothing that
    a DMA has to carry out, becomes a single pool with a core endpoint at each
    end. Reshaping the data on the way -- a layout transformation on either
    side, a link, a repeat count, an asymmetric consumer type -- puts it back
    on DMAs, as does an explicit `#aie.transport<dma>`; an explicit
    `#aie.transport<shared_mem>` that cannot be had is an error. Any other fifo
    becomes one pool per tile, a DMA
    endpoint alongside each core endpoint, and an `aie.route`
    connecting the two DMA ends. A link's participants meet on one pool, one
    segment per participant.

    Buffers, locks and channels are left unassigned; `--aie-objectfifo-allocate`
    fills them in.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoSplitPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEObjectFifoVerify : Pass<"aie-objectfifo-verify", "DeviceOp"> {
  let summary = "Check that a pool and endpoint design is complete";
  let description = [{
    Check the properties an op verifier cannot: that a pool's segments tile its
    element type, that each segment has one endpoint filling it and one draining
    it, that every DMA endpoint is connected by exactly one flow, that no
    loop body releases more objects than it acquires, and that no core must
    release more objects through a pool than the pool's DMA endpoint, bounded
    by an iteration count, will ever move.

    These are completeness rules, so a design that is deliberately partial --
    one whose other half is supplied elsewhere -- may decline to run this pass.

    On a design that passes, it also records on each shim input the outputs
    whose progress proves it consumed (`#aie.consumed_by`), replacing any
    earlier proof; a design that declines this pass keeps its inputs' buffer
    descriptor IDs apart.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoVerifyPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEAssignPacketIds : Pass<"aie-assign-packet-ids", "DeviceOp"> {
  let summary = "Give every packet-switched route a packet id";
  let description = [{
    Fill in the `pkt_id` of every `aie.route` whose packet header leaves it
    open, taking the lowest id nothing on the device holds yet: another
    `aie.packet_flow`, a route or objectfifo that pinned one, or a trace
    packet. A pinned id is kept, and checked against the target's header
    field. Routes are taken in device order, so the assignment is a function
    of the design alone.

    `--aie-objectfifo-allocate` lowers the routes afterwards and expects every
    packet header to be assigned by then.
  }];

  let constructor = "xilinx::AIE::createAIEAssignPacketIdsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];

  let options =
      [Option<"clPacketSwObjectFifos", "packet-sw-objFifos", "bool",
              /*default=*/"false",
              "Make every route packet-switched, whether or not it asked.">,
       Option<"clReserveControllerPacketIds", "reserve-controller-packet-ids",
              "bool", /*default=*/"false",
              "Reserve controller packet IDs for configuration traffic.">,
  ];
}

def AIEObjectFifoAllocate : Pass<"aie-objectfifo-allocate", "DeviceOp"> {
  let summary = "Give pools and endpoints their buffers, locks and channels";
  let description = [{
    Allocate missing pool buffers, synchronization locks and endpoint channels;
    lower routes to circuit/packet flows and emit shim runtime allocations.
    Existing buffers, locks and pinned channels stay fixed. Packet ids are not
    filled in here: a packet header reaching this pass has to be assigned,
    which `--aie-assign-packet-ids` does.

    A route endpoint that a DMA program or runtime task names is given its
    channel after the objectFIFOs' endpoints, by the BDs its static chains
    need. Runtime tasks do not steer the choice, so the device image is the
    same whatever runtime sequence it is built with, and an instruction
    stream built for another sequence runs on it. Each
    `aie.dma_start` naming it then takes that channel's index, and each
    `aiex.dma_configure_task_for` naming it becomes an
    `aiex.dma_configure_task` on the endpoint's tile and channel.

    Where these rules leave a choice (which of two endpoints takes a tile's
    first free channel, which pool is packed first, which route gets the next
    packet ID), it is settled by the design's structure: what each op is and,
    in turn, what it connects to. Op order and symbol names never decide, so a
    design declared in another order or under other names gets the same
    allocation.

    MemTile memory checks count each fixed buffer once (including aliased tile
    coordinates), even without new allocations. Pool sizes use BufferOp's
    DataLayout byte sizing, including BFP. Planning shares the basic sequential
    address layout, including alignment and pinned ranges; bank constraints
    remain with address assignment.

    Buffers may spill to accessible neighboring MemTiles. Locks must be reachable
    by their core and DMA users: per selected segment for counting pairs, per
    pool for binary locks. Generated locks prefer their nominal tile but may move
    to reachable tiles with capacity. DMA channel eligibility includes every
    accessed buffer and lock.

    Preserve successful largest-first plans. On channel exhaustion, retry with
    selected pools' buffers and generated locks local to the accessing endpoint.
    If that search fails, prioritize on-home-tile DMA demand within each MemTile,
    choosing the largest eligible object across homes. Both orders check memory,
    locks and channels, with at most 64 locality combinations per distinct order.

    This is bounded allocation, not a placement-time ban on spilling or a proof
    of infeasibility on failure; it does not undo tile-placement decisions.
    Before placement, each access must have a reachable physical pair compatible
    with known coordinates and tile types. These pairwise checks do not prove a
    jointly feasible placement.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoAllocatePass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIECheckAgainstImage : Pass<"aie-check-against-image", "mlir::ModuleOp"> {
  let summary =
      "Check an instruction stream's static design against its image's";
  let description = [{
    An instruction stream built for an image compiled elsewhere programs the
    resources the image allocated. Run on the stream's resolved module (its
    input_with_addresses.mlir), this pass compares the stream's static
    allocation with the image's, given as `image`: each shim end, DMA chain
    and runtime task channel, the tile holding each buffer, buffer addresses,
    lock ids, BD ids and switchbox connections, each under a name that does
    not depend on where it was put. Where they differ, it fails, listing each
    differing resource and what to pin to keep it stable across shapes.
  }];

  let options =
      [Option<"clImage", "image", "std::string", /*default=*/"\"\"",
              "The image's resolved module (its input_with_addresses.mlir)">,
  ];

  let constructor = "xilinx::AIE::createAIECheckAgainstImagePass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
}

def AIEObjectFifoLowerDMAs : Pass<"aie-objectfifo-lower-dmas", "DeviceOp"> {
  let summary = "Turn DMA endpoints into buffer descriptor chains";
  let description = [{
    Program each DMA endpoint's channel: for every object in its pool, for
    every segment it is responsible for, a buffer descriptor guarded by that
    segment's locks. A tile's chains are laid out by direction, then channel,
    so the BD ids they are later given do not follow the endpoints' op order.

    Consumes `aie.objectfifo.dma_endpoint`.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoLowerDMAsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEObjectFifoLowerCores : Pass<"aie-objectfifo-lower-cores", "DeviceOp"> {
  let summary = "Turn core acquires and releases into lock operations";
  let description = [{
    Replace each core's `aie.objectfifo.acquire` and `aie.objectfifo.release`
    with the locks its endpoint guards and the objects at the front of its
    rotation, kept in rank-0 slots that each release rotates. Loops carrying
    accesses are annotated with the unroll factor over which those rotations
    fold to constants.

    Consumes `aie.objectfifo.core_endpoint`.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoLowerCoresPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect"];
}

def AIEObjectFifoErasePools : Pass<"aie-objectfifo-erase-pools", "DeviceOp"> {
  let summary = "Drop pools that no endpoint works any more";
  let description = [{
    Erase every `aie.objectfifo.pool` nothing refers to any more. Users may
    choose to skip this pass to retain the metadata about which buffers and
    locks belong to which lowered objectFifo.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoErasePoolsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEObjectFifoUnroll : Pass<"aie-objectFifo-unroll", "DeviceOp"> {
  let summary = "Unroll scf.for loops that contain objectFifo operations";
  let description = [{
    Unroll each `scf.for` loop (and its ancestor loops) inside an `aie.core`
    that contains `aie.objectfifo.acquire`/`aie.objectfifo.release` operations,
    using the standard `scf` loop unrolling infrastructure.

    Each such loop is unrolled by the least common multiple of the depths of the
    objectFifos it accesses, so that after the objectFifo stateful transform and
    subsequent `mem2reg`/`canonicalize` the runtime buffer/lock bookkeeping folds
    into constant buffer references and constant lock counts.

    This pass runs after `aie-objectFifo-stateful-transform` (which emits the
    dynamic bookkeeping and annotates every objectFifo loop with the
    `aie.unroll_hint` attribute this pass consumes). The `default-dynamic`
    option selects the lowering for cores that do not pin their own choice:
    when false (the default) their loops are unrolled into the static lowering,
    when true they are left rolled (dynamic, loop-preserving). A core overrides
    the default in either direction via its `dynamic_objfifo_lowering`
    attribute. Either way the hints are stripped and the runtime bookkeeping of
    any dynamic core is tidied by a fold/cleanup sub-pipeline.

    A loop entered holding fewer objectFifo elements than it holds in steady
    state computes its first acquire differently from every later one, which
    keeps that count in a loop-carried value. `peel-first-iteration` peels one
    iteration so that the rest of the loop starts in the steady state. Peeling
    costs a copy of the loop body, so each peel is kept only where it turns the
    loop's lock values into constants.
  }];

  let constructor = "xilinx::AIE::createAIEObjectFifoUnrollPass()";
  let dependentDialects = ["mlir::scf::SCFDialect", "xilinx::AIE::AIEDialect",
  ];
  let options =
      [Option<"clDefaultDynamic", "default-dynamic", "bool",
              /*default=*/"false",
              "Default objectFifo lowering for cores that do not set the "
              "dynamic_objfifo_lowering attribute: true leaves loops rolled "
              "(dynamic), false unrolls them (static).">,
       Option<"clPeelFirstIteration", "peel-first-iteration", "std::string",
              /*default=*/"\"auto\"",
              "Peel the first iteration off objectFifo loops whose lock values "
              "are computed at run time, keeping the peel where it makes them "
              "constant: \"true\", \"false\", or \"auto\" (peel unless "
              "default-dynamic is set).">,
  ];
}

def AIELowerCascadeFlows : Pass<"aie-lower-cascade-flows", "DeviceOp"> {
  let summary = "Lower aie.cascade_flow operations through "
                "`aie.configure_cascade` operations";
  let description = [{
    Replace each aie.cascade_flow operation with an equivalent set of `aie.configure_cascade`
    operations.
  }];

  let constructor = "xilinx::AIE::createAIELowerCascadeFlowsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];
}

def AIEAssignTileCtrlIDs : Pass<"aie-assign-tile-controller-ids", "DeviceOp"> {
  let summary = "Assign controller id per aie.tile_op";
  let description = [{
    For each aie.tile_op used in the design, assign a unique controller ID.
  }];

  let constructor = "xilinx::AIE::createAIEAssignTileCtrlIDsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];
  let options = [Option<"clColumnWiseUniqueIDs", "column-wise-unique-ids",
                        "bool", /*default=*/"true",
                        "Flag to generate controller ids only unique within "
                        "each column. Otherwise globally unique.">,
  ];
}

def AIEAssignTaskCompleteTokenRoutes
    : Pass<"aie-assign-task-complete-token-routes", "DeviceOp"> {
  let summary = "Route AIE4 task-complete tokens to the controller";
  let description = [{
    On AIE4, the microcontroller of the shim tile in column 0 runs the runtime
    sequence and waits on the task-complete tokens of its DMA tasks. A tile
    sends a token from its Control32 ports, as a packet with the tile's
    `controller_id` as its id.

    For every shim tile, and every tile a runtime task or queue push asks for
    a token, this pass adds a packet flow from each Control32 port of the tile
    that the design does not already route to a Controller32 port, to
    Controller32:0 of the shim tile in column 0. A tile without a
    `controller_id` is given the one `aie-assign-tile-controller-ids` would
    give it, or a free packet id if another flow uses that one. Devices of
    other targets, and control-packet overlays, are left alone.
  }];

  let constructor = "xilinx::AIE::createAIEAssignTaskCompleteTokenRoutesPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEImportOverlay : Pass<"aie-import-overlay", "mlir::ModuleOp"> {
  let summary = "Import operations from a referenced overlay device";
  let description = [{
    Copies the operations of the `aie.device` referenced by the `overlay`
    attribute into the referencing device, deduplicating equivalent operations
    and merging routing containers. Both devices must use the same target.
    Unrouted flows are routed with the application after import.
  }];
  let constructor = "xilinx::AIE::createAIEImportOverlayPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def AIEGenerateColumnControlOverlay
    : Pass<"aie-generate-column-control-overlay", "mlir::ModuleOp"> {
  let summary =
      "Generate a standalone control overlay shared by the module's devices";
  let description = [{
    Creates an overlay device and references it from application devices.
    Completion-token flows are imported and routed with each application.
    With configuration enabled, also creates shim-to-controller flows and
    routes the overlay once, before importing its fixed resources.
    Adaptive placement avoids application reservations; fixed placement uses
    shim MM2S channel zero. Supplied overlays must be explicitly referenced.

    With configuration and `multicast-span=w` for `w > 0`, the pass groups core
    tiles into spans of `w` consecutive columns. The first span begins at the
    lowest column containing a core. The pass creates a multicast route for
    each span containing at least two core tiles. The route starts at the
    overlay's control shim DMA channel in the span's lowest occupied column.
    It reaches the TileControl ports of all core tiles in that span.

    All routes use the same packet ID. The pass selects the highest ID unused
    by application devices and tile controllers. It records each route's
    shim DMA allocation symbol, packet ID, and destination tiles in
    `aie.ctrl_pkt_multicast` on the overlay's `aie.device` operation.
    A control packet's `multicast_id` indexes that array.
    The pass retains unicast delivery when no multicast packet ID remains.
  }];
  let constructor = "xilinx::AIE::createAIEGenerateColumnControlOverlayPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
  let options =
      [Option<"configuration", "configuration", "bool", "false",
              "Include and pre-route configuration transport">,
       Option<"adaptive", "adaptive", "bool", "true",
              "Place configuration transport around application resources">,
       ListOption<"coverColumns", "cover-columns", "int",
                  "Additional columns touched by application routing">,
       Option<"packetSwitched", "packet-sw-objFifos", "bool", "false",
              "Count route ends with no packet header as packet switched, "
              "as aie-assign-packet-ids does with this option">,
       Option<"multicastSpan", "multicast-span", "unsigned", "0",
              "With configuration, the columns of each control multicast; 0 "
              "adds none">];
}

def AIEAnnotateShimSharing
    : Pass<"aie-annotate-shim-sharing", "mlir::ModuleOp"> {
  let summary = "Annotate shim endpoints that can share channels";
  let description = [{
    Records module-wide transfer lifetime analysis in aie.shareable_with.
    Explicit attributes take precedence over inferred sharing permissions.
  }];
  let constructor = "xilinx::AIE::createAIEAnnotateShimSharingPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
}

def AIETraceToConfig : Pass<"aie-trace-to-config", "DeviceOp"> {
  let summary = "Lower high-level trace ops to register configuration ops";
  let description = [{
    Converts aie.trace operations to aie.trace.config operations containing
    aie.trace.reg operations that specify register field writes.

    This pass transforms declarative trace configurations into register-level
    specifications that can be further lowered to NPU register writes.

    Note: This pass only does semantic lowering. NPU write generation
    happens in aie-inline-trace-config (AIEX dialect).
  }];

  let constructor = "xilinx::AIE::createAIETraceToConfigPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];
}

def AIETraceRegPackWrites : Pass<"aie-trace-pack-reg-writes", "DeviceOp"> {
  let summary =
      "Pack multiple register field writes into single register writes";
  let description = [{
    Packs multiple aie.trace.reg operations that write to the same register
    into a single aie.trace.reg operation with a combined mask and value.

    This pass operates in two phases:
    1. Convert field+value pairs to mask+shifted_value using register database
    2. Merge multiple writes to the same register with non-overlapping masks

    Example transformation:
    ```mlir
    // Before:
    aie.trace.reg register="Trace_Event0" field="Trace_Event0" value=33
    aie.trace.reg register="Trace_Event0" field="Trace_Event1" value=34

    // After:
    aie.trace.reg register="Trace_Event0" value=0x22210000 mask=0xFFFF0000
    ```

    It is an error for two aie.trace.reg in the same aie.trace block to have
    overlapping masks for the same register.
  }];

  let constructor = "xilinx::AIE::createAIETraceRegPackWritesPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect", ];
}

def AIEInsertTraceFlows : Pass<"aie-insert-trace-flows", "DeviceOp"> {
  let summary = "Insert packet flows and runtime sequence trace setup";
  let description = [{
    For each aie.trace operation, this pass:
    - Creates packet flows from trace ports to shim DMA
    - Groups traces by target shim (minimizes shim usage, ideally 1)
    - Inserts shim buffer descriptors and DMA control setup per shim tile
    - Inserts per-tile timer control register writes
    - Inserts per-shim broadcast and DMA control setup

    All trace configuration is injected at the beginning of the runtime
    sequence, before user data transfer operations.

    By default, multiple trace streams are routed to the same shim DMA
    channel and drained by a single buffer descriptor. With
    `distribute-channels`, traces are round-robin distributed across two
    S2MM DMA channels per shim tile, each with its own BD. Both channels
    share the same host buffer argument (arg_idx) and are split by offset:
    channel 0 starts at the base offset, channel 1 at base + buffer_size.
    The host must allocate 2x buffer_size for the trace buffer.

    With `lateral-routing`, trace destinations are redirected from columns
    with active cores to spare shim NOC columns, reducing data path
    perturbation. Use `lateral-target-col` to force a specific target.

    Where the shims have a dedicated trace DMA (TraceS2MM, AIE4), the trace
    streams drain through it instead of a data S2MM channel. `shim-channel`
    and `default-bd-id` then name a TraceS2MM channel and a BD of its private
    pool; they default to channel 0 and the pool's last BD (3).
    `distribute-channels` has no second channel to use there.
  }];

  let constructor = "xilinx::AIE::createAIEInsertTraceFlowsPass()";

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];

  let options =
      [Option<"clShimChannel", "shim-channel", "int", "1",
              "S2MM DMA channel to use for trace (default: 1; TraceS2MM "
              "channel 0 where the shims have one)">,
       Option<"clDefaultBdId", "default-bd-id", "int", "15",
              "Buffer descriptor ID for trace (default: 15; the last BD of "
              "the TraceS2MM pool where the shims have one)">,
       Option<"clPacketIdStart", "packet-id-start", "int", "1",
              "Starting packet ID for trace flows (default: 1)">,
       Option<"clTraceBurstLength", "burst-length", "int", "64",
              "DMA burst length for trace transfers (default: 64 bytes)">,
       Option<"clDistributeChannels", "distribute-channels", "bool", "false",
              "Distribute traces across multiple S2MM channels per shim tile">,
       Option<
           "clLateralRouting", "lateral-routing", "bool", "false",
           "Route traces to spare columns to minimize data path perturbation">,
       Option<"clLateralTargetCol", "lateral-target-col", "int", "-1",
              "Force lateral routing target column (-1 = auto-detect nearest "
              "spare)">];
}

#endif
