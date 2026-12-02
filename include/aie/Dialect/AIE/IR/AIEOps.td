//===- AIE.td ----------------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_OPS
#define AIE_OPS

include "aie/Dialect/AIE/IR/AIE.td"
include "aie/Dialect/AIE/IR/AIEAttrs.td"
include "aie/Dialect/AIE/IR/AIEInterfaces.td"
include "aie/Dialect/AIE/IR/AIETypes.td"

include "mlir/Dialect/DLTI/DLTIBase.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/DataLayoutInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class AIE_Op<string mnemonic, list<Trait> traits = []>
    : Op<AIE_Dialect, mnemonic, traits>;

include "aie/Dialect/AIE/IR/AIETraceOps.td"

def AIE_DeviceOp
    : AIE_Op<"device", [AIESymbol, AIETarget, HasParent<"mlir::ModuleOp">,
                        SymbolTable, SingleBlockImplicitTerminator<"EndOp">,
                        IsolatedFromAbove, DataLayoutOpInterface,
                        HasDefaultDLTIDataLayout]> {
  let summary = "Define an AIE design targetting a complete device";
  let description = [{
    This operation describes a design that executes on a particular AIEngine device.
    It exists at the toplevel of a design; although currently it does not replace the
    default toplevel module in MLIR, the intention is that this could be the case
    in the future.

    When using this operation, all resources in a physical device are available and
    the design does not need to be concerned with other potential users of a physical
    device.  In addition, within an `aie.device` operation, tile addresses are absolute
    coordinates and are not intended to describe a relocatable design.  To describe
    a portion of a device which may be relocatable, the intention would be to provide another
    operation, for instance maybe `aie.segment`.
    The design itself is described using a region of code contained by the device
    operation.

    Graph-dependent named-use checks run in this device's region verifier,
    after its children have passed their invariants. Verify the containing
    device or module, rather than only a named user, to check those references.

    The optional `has_ctrl_pkt_overlay` attribute marks a design that a
    control-packet reload (`aiecc --load-pdi-to-ctrl-pkt`) installs. The reload
    configures the `@ctrl_pkt_overlay` device first and the rest of the design
    through it, so the router keeps the switch settings the overlay's flows
    take on their own. `aie-generate-column-control-overlay` sets it.
    The optional `overlay` symbol references a routed device whose resources
    remain resident while this design executes. `aie-import-overlay` imports
    those fixed resources before application allocation and routing.

    Example:
    ```
    aie.device(xcvc1902) {
      %tile = aie.tile(1, 1)
      %CORE = aie.core(%tile) { ... }
    }
    ```

    #### Control Multicast Routes

    The `aie.ctrl_pkt_multicast` array declares control multicast routes on
    an overlay device. Each entry contains:

    - `allocation`: a flat symbol reference to an MM2S
      `aie.shim_dma_allocation` in this overlay. It selects the source tile
      and channel.
    - `packet_id`: the stream packet ID for the route.
    - `tiles`: the complete destination list as `#aie.tile<column, row>`.
      The producer must list every destination once and match the fixed route.

    Each allocation-and-packet-ID pair identifies one route. An allocation
    can carry several packet IDs. Distinct allocations can reuse a packet ID.
    Destination lists may overlap. `aiex.control_packet` selects an array
    entry by its zero-based `multicast_id`. `aiex.set_device` selects the
    configuration and its overlay.
  }];

  let arguments = (ins AIEDevice:$device,
      DefaultValuedAttr<SymbolNameAttr, "getDefaultDeviceName()">:$sym_name,
      OptionalAttr<FlatSymbolRefAttr>:$overlay);
  let regions = (region AnyRegion:$body_region);
  let assemblyFormat = [{
    `(` $device `)` ($sym_name^)? regions attr-dict
  }];
  let extraClassDeclaration = [{
    const xilinx::AIE::AIETargetModel &getTargetModel();
    static xilinx::AIE::DeviceOp getForSymbolInModule(mlir::ModuleOp module, llvm::StringRef symbol);
    static xilinx::AIE::DeviceOp getForSymbolInModuleOrError(mlir::ModuleOp module, llvm::StringRef symbol);
    static llvm::StringRef getDefaultDeviceName() { return "main"; }
    // Visits each OpT the device holds outside its runtime sequences, which
    // hold host-side ops alone.
    template <typename OpT, typename FnT>
    void walkOutsideRuntimeSequences(FnT &&fn) {
      (*this)->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        if (llvm::isa<xilinx::AIE::RuntimeSequenceOp>(op))
          return mlir::WalkResult::skip();
        if (auto typed = llvm::dyn_cast<OpT>(op))
          fn(typed);
        return mlir::WalkResult::advance();
      });
    }
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def AIE_LogicalTileOp
    : AIE_Op<"logical_tile", [SkipAccessibilityCheckTrait,
                              DeclareOpInterfaceMethods<TileLike>,
                              DeclareOpInterfaceMethods<
                                  OpAsmOpInterface, ["getAsmResultNames"]>,
                              DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index:$result)> {
  let arguments = (ins AIETileType:$tile_type,
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$col,
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$row);

  let summary = "Declare a logical AIE tile to be placed";
  let description = [{
    This operation creates a logical AIE tile that represents a tile to be
    mapped to a `aie.tile` during placement. Unlike `aie.tile`,
    this operation does not require absolute coordinates and instead uses
    a tile type to specify the kind of tile needed.

    The tile types are:
    - `CoreTile`: Maps to core tiles (tiles with a core, TileDMA, memory,
      and stream connections)
    - `ShimNOCTile`: Maps to shim NOC tiles
    - `ShimPLTile`: Maps to shim PL tiles
    - `MemTile`: Maps to memory tiles (AIE2+ tiles with TileDMA and memory,
      but no core)

    Optional `col` and `row` can be provided as placement hints or constraints.
    Use `?` for unspecified coordinates.

    Examples:
    ```
    // Logical core tile without placement constraints
    %core_tile = aie.logical_tile<CoreTile>(?, ?)

    // Logical shim tile with column hint but unspecified row
    %shim_tile = aie.logical_tile<ShimNOCTile>(0, ?)

    // Logical tile with full placement constraint (effectively fixed)
    %fixed = aie.logical_tile<CoreTile>(2, 3)
    ```
  }];

  let hasCustomAssemblyFormat = 1;

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    TileID getCanonicalTileID();
  }];

  let extraClassDefinition = [{
    void $cppClass::getAsmResultNames(
        function_ref<void(::mlir::Value, ::llvm::StringRef)> setNameFn) {
       std::string tileName = "logical_";
       switch (getTileType()) {
         case AIETileType::CoreTile:
           tileName += "core";
           break;
         case AIETileType::ShimNOCTile:
           tileName += "shim_noc";
           break;
         case AIETileType::ShimPLTile:
           tileName += "shim_pl";
           break;
         case AIETileType::MemTile:
           tileName += "mem";
           break;
       }
       setNameFn(getResult(), tileName);
    }
  }];
}

def AIE_TileOp
    : AIE_Op<"tile", [Pure, DeclareOpInterfaceMethods<TileLike>, IsFlowEndPoint,
                      DeclareOpInterfaceMethods<
                          OpAsmOpInterface, ["getAsmResultNames"]>,
                      DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index:$result)> {
  let arguments = (ins ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$col,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$row);

  let summary = "Declare an AIE tile";
  let description = [{
    This operation creates an AIE tile in the AIE array. We specify the column and the row of the tile.

    A tile encompasses core module (CoreOp), memory module (MemOp), stream switch (SwitchboxOp),
    memory buffer (BufferOp), and lock (LockOp).

    A tile is a logical abstraction. We use a tile to establish ownership of a hardware entity.

    Note that row 0 of the Tile array is different from other rows, since it models the shim interface between
    the AIE array proper and the PL. The South-West/Lower Right most core exists in Tile(0,1).
  }];

  let extraClassDeclaration = [{
    int colIndex() { return getCol(); }
    int rowIndex() { return getRow(); }
    TileID getTileID() { return {getCol(), getRow()}; }
    bool isInternalMemWest() { return ((rowIndex() % 2) == 0); };

    MemOp getMemOp() {
      auto users = getResult().getUsers();
      for(auto user : users)
        if(auto memOp = llvm::dyn_cast<MemOp>(*user))
          return memOp;
      return nullptr;
    }

    CoreOp getCoreOp() {
      auto users = getResult().getUsers();
      for(auto user : users)
        if(auto coreOp = llvm::dyn_cast<CoreOp>(*user))
          return coreOp;
      return nullptr;
    }

    static AIE::TileOp getOrCreate(mlir::OpBuilder builder, AIE::DeviceOp device, int col, int row,
                                   std::optional<mlir::Location> loc = std::nullopt);
  }];

  let assemblyFormat = [{
    `(` $col `,` $row `)` attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDefinition = [{
    void $cppClass::getAsmResultNames(
        function_ref<void(::mlir::Value, ::llvm::StringRef)> setNameFn) {
      std::string tileName =
            getOperationName().str().substr(getOperationName().find('.') + 1);
      // Specialize the SSA value name according to the tile kind
      if (isMemTile())
        tileName = "mem_" + tileName;
      else if (isShimNOCTile())
        tileName = "shim_noc_" + tileName;
      else if (isShimPLTile())
        tileName = "shim_pl_" + tileName;
      else if (isShimTile())
        tileName = "shim_" + tileName;
      setNameFn(getResult(), tileName + "_" +
                                  std::to_string(getCol()) + "_" +
                                  std::to_string(getRow()));
    }
  }];
}

def AIE_EndOp : AIE_Op<"end", [Terminator]> {
  let summary = "end op";
  let description = [{
    A generic terminator operation for AIE ops' regions.
  }];
  let assemblyFormat = [{ attr-dict }];
}

def AIE_SwitchboxOp
    : AIE_Op<"switchbox", [Interconnect, SingleBlockImplicitTerminator<"EndOp">,
                           DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index:$result)> {
  let arguments = (ins Index:$tile);

  let summary = "Declare a switch";
  let description = [{
    This operation represents the switchbox that is part of a tile.  A switchbox is configured
    by code in its region, representing various connections

    Example:
    ```
    %tile = aie.tile(1, 1)
    aie.switchbox(%tile) {
      aie.connect<"West" : 0, "Core" : 1>
    }
    ```
  }];

  let regions = (region AnyRegion:$connections);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    TileOp getTileOp();
    size_t getNumSourceConnections(WireBundle bundle);
    size_t getNumDestConnections(WireBundle bundle);
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<SwitchboxOp>::getAsmResultNames(setNameFn);
    }
  }];
}

def AIE_ShimMuxOp
    : AIE_Op<"shim_mux", [Interconnect, IsShimTile,
                          SingleBlockImplicitTerminator<"EndOp">,
                          DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments = (ins Index:$tile);
  let summary = "Declare a switch in the PL shim";
  let description = [{
    This operation represents the additional interconnect that is part of a shim interface tile.
    Like the `aie.switchbox` operation, `aie.shim_mux` is configured
    by code in its region, but can only contain connect operations

    Example:
    ```
    %tile = aie.tile(1, 1)
    aie.shim_mux(%tile) {
      aie.connect<"North" : 0, "DMA" : 1>
    }
    ```
  }];
  let regions = (region AnyRegion:$connections);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    TileOp getTileOp();
    size_t getNumSourceConnections(WireBundle bundle);
    size_t getNumDestConnections(WireBundle bundle);
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<ShimMuxOp>::getAsmResultNames(setNameFn);
    }
  }];
}

def AIE_ShimDMAOp
    : AIE_Op<"shim_dma", [IsFlowEndPoint, TileElement, HasValidBDs,
                          DeclareOpInterfaceMethods<DmaBody>,
                          HasValidDMAChannels, IsShimNOCTile,
                          DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments = (ins Index:$tile);
  let summary = "Declare a DMA in the PL shim";
  let description = [{
    This operation creates a DMA that belongs to a shim tile.
    The region of a ShimDMAOp is used to setup the DMAs and Block Descriptors.

    Example:
    ```
      %buf = aie.external_buffer : memref<256xi64>
      %lock1 = aie.lock(%t70, 1)

      %dma = aie.shim_dma(%t70) {
          aie.dma_start(MM2S, 0, ^bd0, ^end)
        ^bd0:
          aie.use_lock(%lock1, Acquire, 1)
          aie.dma_bd(%buf : memref<512xi16> offset = 0 len = 512)
          aie.use_lock(%lock1, Release, 0)
          aie.next_bd ^bd0
        ^end:
          aie.end
      }
    ```
    Create the shim_dma for tile `%t70` and setup one DMA channel and one Buffer Descriptor.
  }];
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    TileOp getTileOp();
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<ShimDMAOp>::getAsmResultNames(setNameFn);
    }
  }];
}

def AIE_CoreOp
    : AIE_Op<"core", [ParentOneOf<["DeviceOp", "::mlir::ModuleOp"]>,
                      IsFlowEndPoint, IsCoreTile, TileElement,
                      AutomaticAllocationScope,
                      DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments =
      (ins Index:$tile,
          // Absent means "size it from measured_stack_size, or use this
          // target's default"; read getEffectiveStackSize().
          OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<1>]>>:$stack_size,
          // Where the stack starts, tile-relative. Absent means 0 unless
          // stack_bank requires the allocator to resolve it. The stack grows
          // up from here, so whatever follows it is what an overrun reaches.
          // An explicit run must fit one bank, because aiecc selects a single
          // bank address space for stack accesses. Omit both placement hints
          // to retain legacy placement of stacks larger than a bank.
          OptionalAttr<
              ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$stack_address,
          // Memory bank the stack must sit in. The bank-aware allocator picks
          // an address inside it and writes `stack_address`, the way it does
          // for a `mem_bank`-only aie.buffer.
          OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$stack_bank,
          // Written by aiecc from the call graph of the core's probe link,
          // before placement, or else from its final link. Absent when aiecc
          // cannot measure the core exactly.
          OptionalAttr<
              ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$measured_stack_size,
          // Bytes to set aside for the core's own .data, .rodata and .bss.
          // Absent (0) leaves the region to the largest remaining contiguous
          // run after placing all buffers.
          OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$data_size,
          // Written by aiecc from the linked ELF. Absent when aiecc cannot
          // measure the core; aiecc drops any value its input carries.
          OptionalAttr<
              ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$measured_data_size,
          // Bytes this core's own sections need in each bank, indexed by bank
          // and including padding between output sections. Written by
          // aiecc from a probe link, so that placement can leave the room the
          // real link will need. Absent when there is nothing to probe or the
          // probe could not run, in which case placement proceeds as before.
          // Like every measured_* attribute, aiecc drops any value its input
          // carries.
          OptionalAttr<DenseI32ArrayAttr>:$measured_bank_sizes,
          OptionalAttr<DenseI32ArrayAttr>:$measured_data_ranges,
          // Deprecated: attach link_with to func.func declarations instead and
          // run aie-assign-core-link-files to populate link_files.
          OptionalAttr<StrAttr>:$link_with,
          // Populated by aie-assign-core-link-files; consumed by BCF/ldscript
          // emitters and the aiecc driver.  Specifying both link_with and
          // link_files is an error. These artifacts are ordinary inputs to the
          // core's final link.
          OptionalAttr<StrArrayAttr>:$link_files,
          // Populated by aie-assign-core-link-files from func.func declarations
          // that carry `link_with_mode = "merge"`.  These artifacts are merged
          // into the core's LLVM module (llvm-link) before codegen instead of
          // being handed to the final link.  May coexist with link_files, but a
          // given path must not appear in both.
          OptionalAttr<StrArrayAttr>:$link_merge_files,
          OptionalAttr<StrAttr>:$elf_file,
          OptionalAttr<BoolAttr>:$dynamic_objfifo_lowering,
          // If set to false, suppresses automatic insertion of the
          // parameter-sync preamble (use_lock acquire) by
          // `--aie-lower-scratchpad-parameters`.  Defaults to true when any
          // `aiex.read_scratchpad_parameter` op is present in the core body.
          // Set to false automatically after the preamble has been emitted.
          OptionalAttr<BoolAttr>:$emit_parameter_sync_preamble,
          // Alignment of the unpinned data reservation, measured by aiecc from
          // the probe ELF. A generic buffer alignment can lose bytes to linker
          // padding before an over-aligned global.
          OptionalAttr<ConfinedAttr<
              AIEI32Attr, [IntMinValue<1>]>>:$measured_data_alignment,
          // Start alignment for each bank reservation, indexed like its size.
          OptionalAttr<DenseI32ArrayAttr>:$measured_bank_alignments,
          // Enable the processor bus before starting this core.
          UnitAttr:$processor_bus,
          OptionalAttr<CoreLockAcquiresAttr>:$lock_acquires);
  let summary = "Declare a core module";
  let description = [{
    This operation represents an AIEngine processor core belonging to a tile.
    The region of a CoreOp contains code that gets run on the AIE core.  This code will
    typically be outlined into the LLVM dialect, eventually resulting in a binary file
    for each core.  The name of this file can be be specified using the `elf_file`
    attribute.

    If the `elf_file` attribute is present, no MLIR besides a terminator may be
    present in the core; in that case, the binary file linked dictates what
    will run in the core. The path specified should is relative to the MLIR
    file.

    The optional `lock_acquires` attribute retains a core's acquire conditions
    for teardown after compilation removes its body. It has type
    `#aie.core_lock_acquires`. A complete empty summary declares no acquires;
    an absent or incomplete summary leaves the acquire conditions unknown.
    `aiecc` derives this summary from source cores. Precompiled core ELFs can
    supply it explicitly.

    The `processor_bus` unit attribute requires the device configuration to
    enable this core's processor bus before starting the core. The bus provides
    access to the tile's memory-mapped registers; accessing them while it is
    disabled stalls the core. `--aie-lower-core-issued-configuration` sets this
    attribute when it lowers DMA queue pushes or queue-space polls. Set it
    explicitly when external kernel code needs the same register access.
    Omitting the attribute does not request processor-bus enablement.

    This op has an optional `stack_size` attribute, to control the amount of memory (in bytes)
    reserved for the stack.  When absent the reservation is the larger of the
    target's default (`AIETargetModel::getDefaultCoreStackSize()`) and
    `measured_stack_size` rounded up to the stack ABI alignment, or the default
    alone when `measured_stack_size` is absent.  The stack (and other data allocations)
    are always stored in the local core memory, to avoid conflicts with static data
    allocations in other cores.

    Optional `stack_address` sets the tile-relative byte offset of the stack.
    Optional `stack_bank` constrains its bank; bank-aware allocation resolves a
    bank-only constraint into `stack_address`. Basic-sequential allocation
    requires an address for a bank constraint. An explicitly placed stack must
    fit entirely inside one bank, matching its bank-specific stack address space.
    Its address must satisfy the stack ABI alignment: 32 bytes on AIE1/AIE2,
    64 bytes on AIE2P/AIE2PS.
    Omitting both attributes retains legacy placement at offset zero, including
    stacks larger than one bank.

    Stacks outside bank A are unsupported with Chess. For Peano, moving the stack
    outside bank A requires recompiling the kernels with the matching stack
    address space; `aiecc` rejects this with ordinary precompiled `link_files`
    or deprecated core `link_with` inputs. LLVM IR merged through
    `link_merge_files` can instead be compiled with the core's stack model.

    By default the stack sits directly below the buffers with no clearance, so a
    `stack_size` below the core's use overwrites those buffers. `aiecc` measures
    the stack this core needs from a probe link before placing buffers, and
    writes it to the `measured_stack_size` attribute, so a core that leaves
    `stack_size` absent gets the stack it needs. After the final link it
    measures again, and fails the build when the reservation is smaller than
    the requirement. `aiecc` measures the whole live call chain. That
    chain starts above the core body: the runtime enters at `__start` (crt0), which
    calls `_main_init` (crt1), which calls the core body, which calls its kernels.
    `_main_init` holds a frame that stays live across the whole chain. `aiecc`
    measures the linked core, so the chain covers crt0 and crt1 too.
    `aiecc` drops any `measured_stack_size` its input carries, so the attribute
    stays absent when `aiecc` cannot measure the core. The
    measurement reads the relocations of the linked core, which the Peano link
    keeps and the chess/BCF link drops, so a `--xbridge` build leaves every core
    unmeasured. See `programming_guide/core_data_memory.md` for the mechanism, the
    escape hatches (`--no-measure-stack-size`, `stack_size_override`) and the
    diagnostics.

    This op has an optional `dynamic_objfifo_lowering` attribute, to finely control whether the
    objectfifos in this core should be lowered using the dynamic runtime lowering.

    **External link artifacts.**  The preferred mechanism is to attach a
    `link_with` string attribute to each `func.func` declaration for an
    externally-defined function, then run the `aie-assign-core-link-files` pass.
    That pass traces direct `func.call` edges from each core and writes the
    aggregated, de-duplicated list of artifact paths into the `link_files` and
    `link_merge_files` attributes on this op.  The BCF/ldscript emitters and the
    aiecc driver consume both.

    How an artifact is linked is a property of the metadata, never of the file
    or file extension.  A `func.func` declaration may carry an optional
    `link_with_mode` string attribute alongside `link_with`:

      * absent -- the artifact is an ordinary input to the core's final link,
        and the pass records it in `link_files`;
      * `"merge"` -- the artifact is an LLVM IR module (e.g. as emitted by
        `ExternalFunction(inline=True)`) that must be merged into the core's
        LLVM module with llvm-link before codegen, so that the callee can be
        inlined and no separate object is linked.  The pass records it in
        `link_merge_files`.

    `"merge"` is currently the only accepted `link_with_mode` value, and
    `link_with_mode` without `link_with` is an error.  Both lists may be present
    on the same core, but a given path must not appear in both -- an artifact is
    either merged or linked, not both.  Because the aiecc "unified" flow builds
    one LLVM module for all cores of a device, the pass additionally rejects a
    path that is merged by one core and object-linked by another core of the
    same device.

    The core-level `link_with` attribute is deprecated and kept only for
    backward compatibility.  It always means an ordinary final-link input;
    there is no core-level way to request merging.  It is migrated by
    `aie-assign-core-link-files` (its value is folded into `link_files` and then
    removed).  Specifying both `link_with` and either `link_files` or
    `link_merge_files` on the same CoreOp is a verifier error.

    Examples:
    ```
    %tile = aie.tile(1, 1)
    %lock11_8 = aie.lock(%tile, 8)
    aie.core(%tile) {
      aie.use_lock(%lock11_8, "Acquire", 1)
      aie.use_lock(%lock11_8, "Release", 0)
      aie.end
    }
    ```
    ```
    %tile = aie.tile(3, 3)
    aie.core(%tile) {
      aie.end
    } { stack_size = 2048 : i32, elf_file = "core_33.elf" }
    ```
  }];

  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    TileOp getTileOp();
    bool isMemWest() { return ((rowIndex() % 2) == 0); };
    bool isEmpty();
    /// The stack reservation in bytes: the `stack_size` attribute when set,
    /// otherwise this target's default grown to cover `measured_stack_size`.
    uint32_t getEffectiveStackSize();
    /// Where the stack sits in this tile's data memory. Absent `stack_address`
    /// means offset 0, which is where every core put it before the attribute
    /// existed. A stack_bank-only pin must first be resolved by the allocator
    /// before consumers use this run as its final placement.
    MemoryRun getStackRun();
    /// What assign-buffer-addresses reserves for this core's own sections:
    /// `data_size`, else `measured_data_size`; each `measured_bank_sizes`
    /// bank; each `measured_data_ranges` run.
    llvm::SmallVector<CoreSectionReservation> getSectionReservations();
    /// The measured alignment of the sections in the data region (no
    /// `bank`) or pinned to `bank`; 1 when unmeasured.
    int64_t getSectionAlignment(std::optional<int32_t> bank);
    /// For each of `reservations`, the aie.buffer on this core's tile that
    /// already holds it exactly (the kind, bank or address, and size
    /// assign-buffer-addresses would give it), or null. A buffer holds at
    /// most one reservation.
    llvm::SmallVector<BufferOp> getSectionReservationBuffers(
        llvm::ArrayRef<CoreSectionReservation> reservations);
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<CoreOp>::getAsmResultNames(setNameFn);
    }
  }];

  let builders = [OpBuilder<(ins "mlir::Value":$tile), [{
      build($_builder, $_state, $_builder.getIndexType(), tile);
    }]>];
}

def AIE_DebugOp : AIE_Op<"debug", []> {
  let arguments = (ins AnyType:$arg);
  let summary = "Capture a value for debugging";
  let description = [{
    Output the given value for debugging.  This is primarily used for simulation.
  }];
  let assemblyFormat = [{ `(` $arg `:` type($arg) `)` attr-dict }];
}

def AIE_PLIOOp
    : AIE_Op<"plio", [DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments = (ins AIEI32Attr:$col);
  let summary = "Declare an interface to the PL";
  let description = [{
    An interface to the PL.
  }];
  let assemblyFormat = [{ `(` $col `)` attr-dict }];

  let extraClassDeclaration = [{
    int colIndex() { return getCol(); }
  }];
}

def AIE_ConnectOp
    : AIE_Op<"connect", [ParentOneOf<["SwitchboxOp", "ShimMuxOp"]>]> {
  let arguments = (ins WireBundle:$source_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$source_channel,
      WireBundle:$dest_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$dest_channel);
  let summary = "A circuit-switched connection inside a switchbox";
  let description = [{
    This operation represents a programmed circuit-switched connection in a stream switch.
    It associates a source bundle and source channel with a destination bundle and a destination channel.
    This operation must exist within an `aie.switchbox` or `aie.shim_switchbox` operation.
    All of the `aie.connect` operations in a switchbox must have different destinations.
    All of the `aie.connect` operations must also have a destination which is different from all
    of the `aie.masterset` operations in the same switchbox.

    Example:
    ```
    %tile = aie.tile(1, 1)
    aie.switchbox(%tile) {
      aie.connect<"West" : 0, "Core" : 1>
    }
    ```
  }];

  let assemblyFormat = [{
    `<` $source_bundle `:` $source_channel `,` $dest_bundle `:` $dest_channel `>` attr-dict
  }];

  let extraClassDeclaration = [{
    int sourceIndex() { return getSourceChannel(); }
    int destIndex() { return getDestChannel(); }
    Port sourcePort() { return {getSourceBundle(), sourceIndex()}; }
    Port destPort() { return {getDestBundle(), destIndex()}; }
  }];
}

def AIE_FlowOp
    : AIE_Op<"flow", [ParentOneOf<["DeviceOp", "::mlir::ModuleOp"]>]> {
  let arguments = (ins Index:$source, WireBundle:$source_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$source_channel, Index:$dest,
      WireBundle:$dest_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$dest_channel,
      Variadic<Index>:$vias,
      OptionalAttr<DenseI32ArrayAttr>:$via_ingress_bundles,
      OptionalAttr<DenseI32ArrayAttr>:$via_ingress_channels,
      OptionalAttr<DenseI32ArrayAttr>:$via_egress_bundles,
      OptionalAttr<DenseI32ArrayAttr>:$via_egress_channels);
  let summary = "A logical circuit-switched connection between cores";
  let description = [{
    The `aie.flow` operation represents a circuit switched connection between two endpoints, usually
    `aie.tile` operations.  During routing, this is replaced by `aie.connect` operations which represent
    the programmed connections inside a switchbox, along with `aie.wire` operations which represent
    physical connections between switchboxes and other components.

    An optional `via` list pins the exact tiles and stream-switch ports the flow
    must route through.  Each via is a tuple of a tile value together with the
    ingress and egress port (bundle and channel) the stream uses at that tile,
    so the intermediate switchbox configuration follows from the flow itself.  A
    flow with vias is equivalent to the disaggregated flows that meet on the via
    ports, and `--aie-split-flow-vias` rewrites it into those segments plus a
    local flow for each pinned switchbox hop.

    Example:
    ```
      %00 = aie.tile(0, 0)
      %11 = aie.tile(1, 1)
      %01 = aie.tile(0, 1)
      aie.flow(%00, "DMA" : 0, %11, "Core" : 1)
      aie.flow(%00, "DMA" : 0, %11, "Core" : 1) via (%01 : South : 0 -> North : 0)
    ```
  }];

  let assemblyFormat = [{
    `(` $source `,` $source_bundle `:` $source_channel `,` $dest `,` $dest_bundle `:` $dest_channel `)`
    custom<FlowVias>($vias, $via_ingress_bundles, $via_ingress_channels, $via_egress_bundles, $via_egress_channels)
    attr-dict
  }];

  let hasVerifier = 1;

  let builders = [OpBuilder<
      (ins "mlir::Value":$source, "xilinx::AIE::WireBundle":$source_bundle,
          "int":$source_channel, "mlir::Value":$dest,
          "xilinx::AIE::WireBundle":$dest_bundle, "int":$dest_channel),
      [{
      build($_builder, $_state, source, source_bundle, source_channel, dest,
            dest_bundle, dest_channel, mlir::ValueRange{}, nullptr, nullptr,
            nullptr, nullptr);
    }]>];

  let extraClassDeclaration = [{
    int sourceIndex() { return getSourceChannel(); }
    int destIndex() { return getDestChannel(); }
  }];
  let hasVerifier = 1;
}

def AIE_AMSelOp
    : AIE_Op<"amsel", [HasParent<"SwitchboxOp">,
                       DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments =
      (ins ConfinedAttr<AIEI8Attr, [IntMinValue<0>, IntMaxValue<5>]>:$arbiterID,
          ConfinedAttr<AIEI8Attr, [IntMinValue<0>, IntMaxValue<3>]>:$msel);
  let summary = "Declare an arbiter of a switchbox with a master select value "
                "(arbiter + msel)";
  let description = [{
    A combination of arbiter ID and master select (msel) value.
    This op is used as a pointer to select the arbiter for routing a packet-switched flow

    Example:
    ```
        %a0_0 = aie.amsel<5>(3)
        %m1 = aie.masterset("East" : 0, %a0_0 )
        aie.packet_rules("South" : 0) {
          aie.rule(0x1F, 0x10, %a0_0)
        }
    ```
    This code associates arbiter 5 with msel=3.  A packet-switched connection is made routing
    traffic from the South:0 port to the East:0 port using this arbiter.
    There are 6 arbiters per switchbox and 4 possible master select values.
    See also [MasterSetOp](#aiemasterset-xilinxaiemastersetop),
    [PacketRulesOp](#aiepacket_rules-xilinxaiepacketrulesop), and
    [PacketRuleOp](#aierule-xilinxaiepacketruleop) for more information.
  }];

  let assemblyFormat = [{
    `<` $arbiterID `>` `(` $msel `)` attr-dict
  }];

  let extraClassDeclaration = [{
    int arbiterIndex() { return getArbiterID(); }
    int getMselValue() { return getMsel(); }
  }];

  let builders = [OpBuilder<(ins "int":$arbiterID, "int":$msel), [{
      build($_builder, $_state, $_builder.getIndexType(),
            $_builder.getI8IntegerAttr(arbiterID),
            $_builder.getI8IntegerAttr(msel));
    }]>];
}

def AIE_MasterSetOp
    : AIE_Op<"masterset", [HasParent<"SwitchboxOp">,
                           DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let arguments = (ins WireBundle:$dest_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$dest_channel,
      Variadic<Index>:$amsels, OptionalAttr<BoolAttr>:$keep_pkt_header);
  let summary = "Packet switched input connection";
  let description = [{
    A packet switched connection inside a switchbox.
    This operation specifies the configuration for a master port.

    Example:
    ```
      %a0_m2 = aie.amsel<0>(2)
      aie.masterset("Core" : 0, %a0_m2)
    ```

    The code will configure the master port <"Core" : 0> to use arbiter 0 with msel 2
    (see AMSelOp for more details regarding AMSel)

    In the current architecture, a master port can only be associated with one arbiter. However,
    a master port can be activated by different msels from one arbiter

    Example:
    ```
      %a1_0 = aie.amsel<1>(0)
      %a1_1 = aie.amsel<1>(1)
      %a2_3 = aie.amsel<2>(3)

      aie.masterset("West" : 2, %a1_0, %a2_3) // this is illegal, please don't do this
      aie.masterset("West" : 3, %a1_0, %a1_1) // this is OK
    ```
  }];

  let assemblyFormat = [{
    `(` $dest_bundle `:` $dest_channel `,` $amsels `)` attr-dict
  }];

  let extraClassDeclaration = [{
    int destIndex() { return getDestChannel(); }
    Port destPort() { return {getDestBundle(), destIndex()}; }
    bool keepsPktHeader();
  }];

  let hasVerifier = 1;
}

def AIE_WireOp : AIE_Op<"wire", []> {
  let arguments = (ins Index:$source, WireBundle:$source_bundle, Index:$dest,
      WireBundle:$dest_bundle);
  let summary = "A bundle of physical wires between components";
  let description = [{
    The `aie.wire` operation represents a physical set of connections between components in a Versal device.
    Typically, these components are switches, represented by an `aie.switchbox` operation, and tiles,
    represented by an [aie.tile](#aietile-xilinxaietileop) operation.
  }];

  let assemblyFormat = [{
    `(` $source `:` $source_bundle `,` $dest `:` $dest_bundle `)` attr-dict
  }];
}

def AIE_PacketRulesOp
    : AIE_Op<"packet_rules", [SingleBlockImplicitTerminator<"EndOp">]> {
  let arguments = (ins WireBundle:$source_bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$source_channel);
  let regions = (region AnyRegion:$rules);
  let summary = "Packet switched routing rules";
  let description = [{
    This operation defines packet-switched routing configuration for packets entering a switchbox.
    It references a port of the containing switchbox, which must be unique among other packetRules
    operations and [aie.connect]($aieconnect-aieconnectop) operations in the containing switchbox.
    It contains a region of up to 4 [aie.rule](#aierule-xilinxaiepacketruleop) operations.

    See [aie.rule](#aierule-xilinxaiepacketruleop) for an example.
  }];

  let assemblyFormat =
      [{ `(` $source_bundle `:` $source_channel `)` regions attr-dict }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    int sourceIndex() { return getSourceChannel(); }
    Port sourcePort() { return {getSourceBundle(), sourceIndex()}; }
  }];
}

def AIE_PacketRuleOp : AIE_Op<"rule", [HasParent<"PacketRulesOp">]> {
  let arguments = (ins AIEI8Attr:$mask, AIEI8Attr:$value, Index:$amsel);
  let summary = "Packet switched routing rule";
  let description = [{
    This operation defines a matching rule and a destination for packet-switched
    connections in a switchbox.  Routing is based on the ID field of packet arriving on the
    matching port of the containing [aie.packetRules](#aiepacket_rules-xilinxaiepacketrulesop).
    The ID is first bitwise-AND'd with the mask and then checked for equality with the given ID.
    It is routed to arbiter and master set associated with the first matching entry.

    Example:
      LUT ID  |  Mask     | ID          | Arbiter | Msel
      ---     | ---       | ---         | ---     | ---
      0       |  5'b11111 | 5'b00010    | 4       | 1
      1       |  5'b11011 | 5'b00001    | 3       | 2
      2       |           |             |         |
      3       |           |             |         |

    If a packet flow that has an ID of 2, it will be directed to the arbiter 4 with msel 1,
    If a packet flow that has an ID of 1 or 5, it will be directed to the arbiter 3 with msel 2,

    We encapsulate the configuration table as follows:
    Example:
    ```
      %a4_1 = aie.amsel<4>(1)
      %a3_2 = aie.amsel<3>(2)

      aie.packet_rules("Core" : 0) {
        aie.rule(0x1F, 0x2, %a4_1)
        aie.rule(0x1B, 0x1, %a3_2)
      }
    ```
  }];

  let extraClassDeclaration = [{
    int maskInt() { return getMask(); }
    int valueInt() { return getValue(); }
  }];

  let assemblyFormat = [{
    `(` $mask `,` $value `,` $amsel `)` attr-dict
  }];
}

def AIE_PacketFlowOp
    : AIE_Op<"packet_flow", [ParentOneOf<["DeviceOp", "::mlir::ModuleOp"]>,
                             SingleBlockImplicitTerminator<"EndOp">]> {
  let summary = "Packet switched flow";
  let description = [{
    A logical packet-switched flow between tiles.  During place and
    route, this is replaced by MasterSets and PacketRules inside
    switchboxes.

    The optional attribute keep_pkt_header indicates whether each
    data packet's packet header gets preserved at the flow's
    destination. The optional attribute priority_route routes the flow
    first, on its own, and the other flows route around it. If the design
    cannot route that way, the flow routes with the others.

    The optional attribute mask, written after the ID in the parentheses,
    states the packet-rule mask of the flow. A slave port accepts a packet
    when `incoming & mask == ID`, so the flow claims every ID that agrees
    with ID on the bits the mask selects. When the attribute is absent, the
    router decides the mask that matches the given ID and rejects known IDs
    from other routes. The ID must have no bit outside the mask, or no packet
    can match.

    A packet flow with via waypoints represents one linear route section and
    must have exactly one source and one destination. Packet broadcasts and
    merges use separate linear sections around materialized switchbox
    configuration.

    Example:
    ```
      %01 = aie.tile(0, 1)
      // Claims 0x10 through 0x13: the mask ignores the low two bits.
      aie.packet_flow(0x10, mask = 0x1c) {
        aie.packet_source<%01, "Core" : 0>
        aie.packet_dest<%01, "Core" : 0>
      }
    ```
  }];

  let arguments = (ins AIEI8Attr:$ID, OptionalAttr<AIEI8Attr>:$mask,
      OptionalAttr<BoolAttr>:$keep_pkt_header,
      OptionalAttr<BoolAttr>:$priority_route, Variadic<Index>:$vias,
      OptionalAttr<DenseI32ArrayAttr>:$via_ingress_bundles,
      OptionalAttr<DenseI32ArrayAttr>:$via_ingress_channels,
      OptionalAttr<DenseI32ArrayAttr>:$via_egress_bundles,
      OptionalAttr<DenseI32ArrayAttr>:$via_egress_channels);
  let regions = (region AnyRegion:$ports);

  let assemblyFormat = [{
    `(` $ID (`,` `mask` `=` $mask^)? `)` regions
    custom<FlowVias>($vias, $via_ingress_bundles, $via_ingress_channels, $via_egress_bundles, $via_egress_channels)
    attr-dict
  }];
  let hasVerifier = 1;

  let builders = [OpBuilder<(ins "uint8_t":$ID,
                                "mlir::BoolAttr":$keep_pkt_header,
                                "mlir::BoolAttr":$priority_route),
                            [{
      build($_builder, $_state, ID, nullptr, keep_pkt_header, priority_route,
            mlir::ValueRange{}, nullptr, nullptr, nullptr, nullptr);
    }]>,
                  OpBuilder<(ins "mlir::IntegerAttr":$ID,
                                "mlir::BoolAttr":$keep_pkt_header,
                                "mlir::BoolAttr":$priority_route),
                            [{
      build($_builder, $_state, ID, nullptr, keep_pkt_header, priority_route,
            mlir::ValueRange{}, nullptr, nullptr, nullptr, nullptr);
    }]>];

  let extraClassDeclaration = [{
    int IDInt() { return getID(); }
  }];
}

def AIE_PacketSourceOp : AIE_Op<"packet_source", [HasParent<"PacketFlowOp">]> {
  let arguments = (ins Index:$tile, WireBundle:$bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$channel);
  let summary = "A sourceport";
  let description = [{
    An object representing the destination of a packet-switched flow. This must exist
    within an [aie.packet_flow](#aiepacket_flow-xilinxaiepacketflowop) operation.

    See [aie.packet_flow](#aiepacket_flow-xilinxaiepacketflowop) for an example.
  }];

  let assemblyFormat = [{
    `<` $tile `,` $bundle `:` $channel `>` attr-dict
  }];

  let extraClassDeclaration = [{
    int channelIndex() { return getChannel(); }
    Port port() { return {getBundle(), channelIndex()}; }
  }];
  let hasVerifier = 1;
}

def AIE_PacketDestOp : AIE_Op<"packet_dest", [HasParent<"PacketFlowOp">]> {
  let arguments = (ins Index:$tile, WireBundle:$bundle,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$channel);
  let summary = "A destination port";
  let description = [{
    A object representing the destination of a packet-switched flow. This must exist
    within an [aie.packet_flow](#aiepacket_flow-xilinxaiepacketflowop) operation. The destination
    Must be unique within a design.

    See [aie.packet_flow](#aiepacket_flow-xilinxaiepacketflowop) for an example.
  }];

  let assemblyFormat = [{
    `<` $tile `,` $bundle `:` $channel `>` attr-dict
  }];

  let extraClassDeclaration = [{
    int channelIndex() { return getChannel(); }
    Port port() { return {getBundle(), channelIndex()}; }
  }];
  let hasVerifier = 1;
}

def AIE_DMABDPACKETOp : AIE_Op<"dma_bd_packet", []> {
  let summary = "Enable packet headers for a dma block descriptor";
  let description = [{
    This operation enables packet headers for a block descriptor for DMA operations. In particular, it specifies
    the packet type (3-bits) and packet ID (5-bits).

    This operation must be used in an MLIR block that lives inside a MemOp's region, and before aie.dma_bd.
    The block descriptor specifies what lock to use and the buffer configuration.

    Example:
    ```
      // this defines a BD that uses lock %lck0 and buffer %buf0
      ^bd5:
        aie.use_lock(%lck, "Acquire", 0)
        aie.dma_bd_packet(0x4, 0xD)
        aie.dma_bd(%buf0 : memref<512xi32> offset = 0 len = 512)
        aie.use_lock(%lck, "Release", 1)
        br ^bd6 // point to the next Block, which is also a different Block Descriptor
    ```
  }];

  let arguments = (ins AIEI32Attr:$packet_type, AIEI32Attr:$packet_id);

  let assemblyFormat = [{
    `(` $packet_type `,` $packet_id `)` attr-dict
  }];

  let extraClassDeclaration = [{
    int getPacketID() { return getPacketId(); }
  }];

  let hasVerifier = 1;
}

def AIE_DMABDOp : AIE_Op<"dma_bd", [AttrSizedOperandSegments]> {
  let summary = "Declare a dma buffer descriptor op";
  let description = [{
    This operation describes a buffer descriptor for DMA operations. In particular, it specifies
    what buffer to use, and optionally:

        1. the offset into the buffer;
        2. the transfer length;
        3. the sizes and strides for n-d tensor addressing (described below);
        4. the "bd_id" with which to associate the buffer descriptor (most often left empty);
        5. the number of zeros to pad before and after every dimension of an n-d tensor (described below);
        6. the burst length to use for the DMA operation. This option is only available for data movement between the host memory and Shim NOC tiles.
          The default value of 0 is interpreted as the maximum available burst length in the architecture.
        7. the raw 4-bit `AxCACHE` value to use for the DMA's AXI-MM transfers. This option is only available for
          data movement between the host memory and Shim NOC tiles. If unset, `AIETargetModel::getDefaultAxCache()`
          supplies the value.

    `offset`, `len`, `size`s and `stride`s are all denominated in element width; e.g., transferring the whole of
    `memref<512xi32>` means `len == 512`, and also while transferring the whole of `memref<512xi16>`, `len == 512`.

    The only caveat to this "everything-is-in-terms-of-element-width" rule is regarding the inner-most dimension's stride
    (see [Important gotcha regarding strides](#important-gotcha-regarding-strides) below).

    `dma_bd` ops must appear in their own BBs (basic blocks) and such BBs can (optionally) include `use_lock`
    operations (specifying an "acquire" and a "release" lock; see the `use_lock` operation) and subsequent BDs in
    a "chain" of BDs (using `next_bd` as a "jump" to the next BB which contains a `dma_bd`).

    Example:
    ```
      // this defines a BD that uses lock %lck0 and buffer %buf0
      ^bd5:
        aie.use_lock(%lck, "Acquire", 0)
        // transfer the first 32 elements of the memref
        aie.dma_bd(%buf0 : memref<128xi32> offset = 0 len = 32)
        aie.use_lock(%lck, "Release", 1)
        aie.next_bd ^bd6 // point to the next bb, which describes the next buffer descriptor
      ^bd6:
        aie.use_lock(%lck, "Acquire", 1)
        // transfer the last 32 elements of the memref
        aie.dma_bd(%buf1 : memref<128xi32> offset = 96 len = 32)
        aie.use_lock(%lck, "Release", 0)
        aie.next_bd ^end

      ...

      // this defines a BD that does not use any lock
      ^bd8:
        aie.dma_bd(%buf2 : memref<64xi32> offset = 0 len = 64)
    ```

    #### Background/context

    A DMA channel in a Memory Module can process one buffer descriptor after another by chaining them.
    There are 16 buffer descriptors per Core memory module and 48 buffer descriptors per Memtile memory module.
    They are shared by four DMA channels (or 12).

    #### DMA Data Layout Transformations on AIE-ML Devices

    AIE-ML devices can apply data layout transformations at the buffer
    descriptor level. These transformation are described by strides and sizes in up to three dimensions (four
    dimensions on memtiles). Strides and sizes can be supplied to the `dma_bd`
    through an optional argument, an array of "tuple-like" attributes `bd_dim_layout<size, stride>`.

    The first element of this array gives the outer-most dimension's stride and
    size, the last element of the array gives the inner-most dimension's stride and size.
    We can model the access pattern strides and sizes generate by a series of
    nested loops. In general, a set of strides and sizes like this...

    ```
    [<size_2, stride_2>, <size_1, stride_1>, <size_0, stride_0>]
    ```

    ...translates to an access pattern that can be expressed like this:

    ```
    int *buffer;  // i32
    for(int i = 0; i < size_2; i++)
      for(int j = 0; j < size_1; j++)
        for(int k = 0; k < size_0; k++)
          // access/store element at/to buffer[  i * stride_2
          //                                   + j * stride_1
          //                                   + k * stride_0]
    ```

    The following example shows an access pattern that corresponds to
    alternating between even and odd elements of the buffer/stream every 8
    elements:

    ```
    aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 128 sizes = [8, 2, 8] strides = [16, 1, 2])
    ```

    implies

    ```
    for(int i = 0; i < 8 /*size_2*/; i++)
      for(int j = 0; j < 2 /*size_1*/; j++)
        for(int k = 0; k < 8 /*size_0*/; k++)
          // access/store element at/to index (i * 16 /*stride_2*/ + j * 1 /*stride_1*/ + k * 2 /*stride_0*/)
    ```

    #### Important gotcha regarding strides

    All strides are expressed in multiples of the element width (just like `len` and `offset`)
    **with the caveat that the inner-most dimension's stride must be 1**.

    ## DMA constant padding on AIE-ML Devices

    AIE-ML devices can apply constant padding at the buffer descriptor level, described with pairs of padding
    counts before and after a dimension, to all dimensions in the data layout transformations. The padding
    counts can be supplied to the `dma_bd` through an optional argument, an array of "tuple-like" attributes
    `bd_pad_layout<const_pad_before, const_pad_after>`. The pad value is specified on a per-channel basis
    rather than on each BD. All counts are expressed in multiples of the element width.

    ## BD iteration

    On devices that support it, a BD can advance the address it accesses on each
    execution, via the optional `iteration` attribute
    (`#aie.bd_iteration<size, stride, current>`): execution `k` adds an offset of
    `((current + k) % size) * stride` (in elements) to its configured address.
    The offset advances for `size` executions (with wrapping); `current` selects
    the starting step (default 0). `stride` is given in element width and is
    scaled to whole 32-bit words during lowering. Omitting the attribute (or
    `size <= 1`) disables iteration. Lowers to
    `XAie_DmaSetBdIteration(stride, size, current)`.

    #### Important gotcha regarding APIs for raw register writes

    The SAME hardware iteration register is also written by `aiex.npu.writebd`
    and the runtime-sequence (DMA-task) lowering, through an `iteration_*`
    family with the SAME names but a DIFFERENT convention; those are RAW
    register values, i.e., stored off by one (`iteration_size = 3` means four
    executions), `iteration_stride` in 32-bit words, no bounds/alignment help.
    `aie.dma_bd` uses TRUE / element values and the lowering applies the `-1`
    bias and the element->word scaling.

    Do NOT copy an iteration number between the two ops: e.g. `size = 1` disables
    iteration here, but `iteration_size = 1` means *two* executions on
    `writebd`.

    Inside a runtime-sequence DMA task (`aiex.dma_configure_task`), the
    attribute takes the iteration register that the outermost `sizes`/`strides`
    dimension would otherwise fill, so such a BD gives one dimension fewer.

    ## Runtime length

    A shim DMA BD in a runtime sequence can take part of its length from an
    `aiex.scratchpad_parameter`: with `length_parameter = @n` and
    `length_unit = u`, the BD moves `len + n * u` elements, where `n` is the
    value the host writes to the parameter. `len` stays the length for `n = 0`,
    and may itself be 0 so that the BD moves exactly `n` units; `sizes` and
    `strides` then still give the shape of each unit. The lowering writes the
    BD with the static length, then emits an `aiex.npu.update_from_scratchpad`
    that adds `n * u` to the BD's `Buffer_Length` word. A BD with an iteration
    dimension gets the added length on every iteration.

    ```
    aiex.scratchpad_parameter @n : i32
    ...
    %t = aiex.dma_configure_task_for @of_in {
      aie.dma_bd(%in : memref<4096xbf16> offset = 0 len = 64)
          {length_parameter = @n, length_unit = 64 : i32}
      aie.end
    }
    %rows = aiex.dma_configure_task_for @of_rows {
      aie.dma_bd(%in : memref<4096xi32> offset = 0 len = 0
                 sizes = [2, 2, 4] strides = [16, 4, 1])
          {length_parameter = @n, length_unit = 8 : i32}
      aie.end
    }
    ```

    The length works with either parameter kind, so one parameter can set both
    a core's trip count (`aiex.read_scratchpad_parameter`) and the length of
    the transfers feeding it, or both a transfer's `offset_parameter` and its
    length.

    Constraints. The firmware's register update clears the low two bits of the
    length word before adding to it, and the stride of a size-1 dimension is
    not encoded in the BD:
    - Shim NOC tiles on AIE2 and AIE2P only.
    - `len` and `length_unit` must both be multiples of 16 bytes.
    - With a data layout transformation that is not a contiguous scan, the
      added length continues the third dimension. A pattern whose third
      dimension has size one but whose second does not (such as
      `sizes = [2, 8]`) is lowered with its second dimension in the third, so
      the added length continues that one instead. The dimension continued
      needs a size above one (a size-1 dimension's stride is not encoded), and
      `length_unit` must be a multiple of the elements moved per step of it
      (the product of the sizes inside it).
    - An `aiex.dma_configure_task` whose BD has an iteration dimension runs
      only once unless it is pushed with a `repeat_count`, set on the task or
      on its `aiex.dma_start_task`; this is not specific to the runtime
      length, but a runtime length makes it easy to miss.

    `bd_tag` and `out_of_order_tag` are temporary compiler attributes used
    before hardware BD IDs are assigned. `bd_tag` identifies a descriptor;
    a sender's `out_of_order_tag` references the receiving descriptor by that
    tag. `--aie-assign-bd-ids` resolves the reference to `out_of_order_id` and
    removes both temporary attributes. Tags are compiler identifiers, not
    packet-routing IDs or hardware BD IDs.
  }];

  let arguments = (ins AnyRankedOrUnrankedMemRef:$buffer,
      // offset/len are denominated in element width (not bytes).
      // Can be given as a static attribute or a runtime SSA value. If neither
      // are given, we assume zero for the offset and the memref's full buffer
      // length for the length.
      Optional<AnySignlessIntegerOrIndex>:$offset,
      Optional<AnySignlessIntegerOrIndex>:$len,
      OptionalAttr<AIEI32Attr>:$static_offset,
      OptionalAttr<AIEI32Attr>:$static_len,
      // n-d tensor addressing: sizes/strides as a mixed static/dynamic index
      // list (DynamicIndexList), mirroring aiex.npu.dma_memcpy_nd. A constant
      // lands in static_sizes/static_strides; a runtime value becomes an
      // operand. Outermost dimension first.
      Variadic<AnySignlessIntegerOrIndex>:$sizes,
      Variadic<AnySignlessIntegerOrIndex>:$strides,
      OptionalAttr<DenseI64ArrayAttr>:$static_sizes,
      OptionalAttr<DenseI64ArrayAttr>:$static_strides,
      OptionalAttr<BDPadLayoutArrayAttr>:$pad_dimensions,
      // BD id. Can be given as runtime (_val) or static; mutually exclusive.
      Optional<I32>:$bd_id_val, OptionalAttr<AIEI32Attr>:$bd_id,
      OptionalAttr<PacketInfoAttr>:$packet,
      // Sender-side id stamped into the packet header. Selects which receive
      // BD (by bd id) an out-of-order S2MM channel places this data into.
      OptionalAttr<AIEI32Attr>:$out_of_order_id,
      // Compiler-assigned identifier for references to this descriptor before
      // --aie-assign-bd-ids assigns its hardware BD ID.
      OptionalAttr<AIEI32Attr>:$bd_tag,
      // The receiving descriptor's bd_tag. --aie-assign-bd-ids replaces this
      // reference with that descriptor's hardware ID in out_of_order_id.
      OptionalAttr<AIEI32Attr>:$out_of_order_tag,
      DefaultValuedOptionalAttr<AIEI32Attr, "0">:$burst_length,
      // AxCACHE is shim-NOC-only, like burst_length. It is left unset (rather
      // than DefaultValuedOptionalAttr, whose value must be a TableGen literal)
      // so that all backends can source a consistent default from
      // AIETargetModel::getDefaultAxCache() when absent.
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>,
                                             IntMaxValue<15>]>>:$axcache,
      // The BD's iteration state; see the "## BD iteration" section above.
      OptionalAttr<BDIterationAttr>:$iteration,
      // if set, the aiex.scratchpad_parameter value added to the BD's address
      // as an offset. The value is an ELEMENT count, scaled by the buffer's
      // element size at lowering. The firmware masks the address register
      // with 0xFFFFFFFC, so on an element type narrower than 4 bytes a value
      // that is not a multiple of 4 / gcd(4, element_bytes) elements is
      // rounded DOWN to the 4-byte boundary below, silently. The static
      // offset is rejected in the same situation; this one cannot be, so it
      // only warns.
      OptionalAttr<FlatSymbolRefAttr>:$offset_parameter,
      // Set by --aie-lower-scratchpad-parameters from $offset_parameter: the
      // scratchpad state-table index whose value is used as the BD address
      // offset. After lowering, $offset_parameter is removed in favor of this
      // attribute.
      OptionalAttr<UI8Attr>:$offset_state_table_idx,
      // If set, the aiex.scratchpad_parameter value n lengthens the BD at run
      // time: it moves len + n * length_unit elements. See the "## Runtime
      // length" section above.
      OptionalAttr<FlatSymbolRefAttr>:$length_parameter,
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<1>]>>:$length_unit,
      // Set by --aie-lower-scratchpad-parameters from $length_parameter, which
      // it replaces, like $offset_state_table_idx.
      OptionalAttr<UI8Attr>:$length_state_table_idx,
      // Set by --aie-lower-scratchpad-parameters when the length parameter is
      // core kind, whose state-table slot holds n << 2 rather than n.
      UnitAttr:$length_core_encoded,
      // should never be assigned by user...
      OptionalAttr<AIEI32Attr>:$next_bd_id);

  let hasVerifier = 1;
  let assemblyFormat = [{
    `(` $buffer `:` type($buffer)
    ( `offset` `=` custom<DynamicScalar>($offset, $static_offset, type($offset))^ )?
    ( `len` `=` custom<DynamicScalar>($len, $static_len, type($len))^ )?
    ( `sizes` `=` custom<TypedDynamicIndexList>($sizes, $static_sizes, type($sizes))^ )?
    ( `strides` `=` custom<TypedDynamicIndexList>($strides, $static_strides, type($strides))^ )?
    ( `pad` $pad_dimensions^ )?
    `)`
    ( `bd_id_val` $bd_id_val^ `:` type($bd_id_val) )?
    attr-dict
  }];

  let extraClassDeclaration = [{
    // Shared base builder for the int-taking OpBuilder overloads: routes the
    // constant offset/len to the static_offset/static_len attributes (no
    // arith.constant materialized) and decomposes a BDDimLayoutArrayAttr
    // (outermost-first) into all-static static_sizes / static_strides arrays (no
    // dynamic operands).
    static void buildWithConstants(
        ::mlir::OpBuilder &builder, ::mlir::OperationState &state,
        ::mlir::Value buffer, int32_t offset, int32_t len,
        BDDimLayoutArrayAttr dims, BDPadLayoutArrayAttr padDims,
        PacketInfoAttr packet);

    // Mixed static/dynamic builder: splits offset/len and each sizes/strides
    // entry into the operand + static attribute pair via the upstream
    // dispatchIndexOpFoldResults helper. An empty sizes/strides list leaves the
    // corresponding static array unset so it elides.
    static void buildMixed(
        ::mlir::OpBuilder &builder, ::mlir::OperationState &state,
        ::mlir::Value buffer, ::mlir::OpFoldResult offset,
        ::mlir::OpFoldResult len,
        ::llvm::ArrayRef<::mlir::OpFoldResult> sizes,
        ::llvm::ArrayRef<::mlir::OpFoldResult> strides,
        BDPadLayoutArrayAttr padDims, PacketInfoAttr packet);

    BufferOp getBufferOp();
    int32_t getBufferElementTypeWidthInBytes() {
      mlir::DataLayout dataLayout = mlir::DataLayout::closest(*this);
      auto bufferType = llvm::cast<mlir::BaseMemRefType>(getBuffer().getType());
      return dataLayout.getTypeSize(bufferType.getElementType());
    }

    // The offset/len as a compile-time constant: the static_offset/static_len
    // attribute, or a constant-valued operand folded down. Returns nullopt for a
    // genuine runtime value.
    std::optional<int32_t> getConstantOffset() {
      if (auto attr = getStaticOffset())
        return static_cast<int32_t>(*attr);
      if (getOffset())
        if (auto c = ::mlir::getConstantIntValue(getOffset()))
          return static_cast<int32_t>(*c);
      return std::nullopt;
    }
    std::optional<int32_t> getConstantLen() {
      if (auto attr = getStaticLen())
        return static_cast<int32_t>(*attr);
      if (getLen())
        if (auto c = ::mlir::getConstantIntValue(getLen()))
          return static_cast<int32_t>(*c);
      return std::nullopt;
    }

    // The bd_id as an OpFoldResult: the runtime operand if present, else the
    // static bd_id attribute. Null when neither is set.
    ::mlir::OpFoldResult getBdIdValue() {
      if (::mlir::Value v = getBdIdVal())
        return v;
      if (auto id = getBdId())
        return ::mlir::IntegerAttr::get(
            ::mlir::IntegerType::get(getContext(), 32), *id);
      return {};
    }

    // True when the BD carries an explicit length (runtime operand or
    // static_len attribute), even a runtime one for which getConstantLen() is
    // nullopt.
    bool hasLen() { return getLen() || getStaticLen().has_value(); }
    bool hasOffset() { return getOffset() || getStaticOffset().has_value(); }

    // sizes/strides as mixed static/dynamic index lists (DynamicIndexList),
    // mirroring aiex.npu.dma_memcpy_nd. Outermost dimension first.
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSizes();
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedStrides();

    // Consumers of the mixed lists index past the end of the operand range on
    // a mismatch (llvm #179401). A BD in a DMA task reaches its parent op's
    // verifier before its own, so that verifier must call this directly.
    ::mlir::LogicalResult verifyMixedSizesAndStrides();

    // Rejects a constant transfer reaching past a static-shaped local buffer.
    // Task BDs skip DMABDOp::verify, so their parent's verifier calls this too.
    ::mlir::LogicalResult verifyTransferInBounds();

    // Reconstruct the historical BDDimLayoutAttr list (outermost-first) by
    // folding the mixed sizes/strides to constants. Returns:
    //   - empty vector if there are no dimensions (linear transfer);
    //   - nullopt (and calls emitError) if any size/stride is a runtime value
    //     on this static path, or the sizes/strides counts disagree.
    std::optional<::llvm::SmallVector<BDDimLayoutAttr>>
    getFoldedDimensions(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError);
    // Convenience: fold with a default error emitter (this->emitOpError()).
    std::optional<::llvm::SmallVector<BDDimLayoutAttr>> getConstantDimensions();

    uint64_t getLenInBytes() {
      if (std::optional<int32_t> len = getConstantLen(); len.has_value())
        return static_cast<uint64_t>(static_cast<uint32_t>(len.value())) *
               static_cast<uint64_t>(getBufferElementTypeWidthInBytes());
      auto memrefType = llvm::dyn_cast<mlir::MemRefType>(getBuffer().getType());
      if (!memrefType)
        return 0; // Unranked memref without explicit len
      return static_cast<uint64_t>(memrefType.getNumElements()) *
             static_cast<uint64_t>(getBufferElementTypeWidthInBytes());
    }
    // The bytes moved with a zero length parameter: the constant len, or the
    // whole static buffer when len is omitted and sizes/strides are static.
    // Nullopt for a runtime len.
    std::optional<int64_t> getStaticLenInBytes();
    int64_t getOffsetInBytes() {
      return static_cast<int64_t>(getConstantOffset().value_or(0)) *
             static_cast<int64_t>(getBufferElementTypeWidthInBytes());
    }

    // $axcache, or the target's default when unset. The single place the
    // fallback rule lives; every backend emitting an AXI-MM BD goes through
    // this rather than repeating the value_or.
    uint32_t getAxcacheOrDefault();
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
  let builders =
      [OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len), [{
      buildWithConstants($_builder, $_state, buffer, offset, len,
                         BDDimLayoutArrayAttr{}, BDPadLayoutArrayAttr{},
                         PacketInfoAttr{});
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDDimLayoutArrayAttr":$dims),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len, dims,
                         BDPadLayoutArrayAttr{}, PacketInfoAttr{});
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDPadLayoutArrayAttr":$paddims),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len,
                         BDDimLayoutArrayAttr{}, paddims, PacketInfoAttr{});
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDDimLayoutArrayAttr":$dims,
                     "BDPadLayoutArrayAttr":$paddims),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len, dims, paddims,
                         PacketInfoAttr{});
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "PacketInfoAttr":$pkt),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len,
                         BDDimLayoutArrayAttr{}, BDPadLayoutArrayAttr{}, pkt);
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDDimLayoutArrayAttr":$dims, "PacketInfoAttr":$pkt),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len, dims,
                         BDPadLayoutArrayAttr{}, pkt);
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDPadLayoutArrayAttr":$paddims, "PacketInfoAttr":$pkt),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len,
                         BDDimLayoutArrayAttr{}, paddims, pkt);
    }]>,
       OpBuilder<(ins "mlir::Value":$buffer, "int":$offset, "int":$len,
                     "BDDimLayoutArrayAttr":$dims,
                     "BDPadLayoutArrayAttr":$paddims, "PacketInfoAttr":$pkt),
                 [{
      buildWithConstants($_builder, $_state, buffer, offset, len, dims, paddims,
                         pkt);
    }]>];
}

def AIE_DMAStartOp
    : AIE_Op<"dma_start", [ParentOneOf<["MemOp", "MemTileDMAOp",
                                        "mlir::func::FuncOp", "ShimDMAOp"]>,
                           Terminator,
                           DeclareOpInterfaceMethods<InferTypeOpInterface>,
                           DeclareOpInterfaceMethods<SymbolUserOpInterface>]>,
      Results<(outs I1:$valid)> {

  let summary = "An op to start DMA";
  let description = [{
    This operation declares a DMA channel to be used for data transfer. It usually exists inside
    either a MemOp (representing a TileDMA), a MemTileDMAOp (representing a DMA in a MemTile),
    or in a ShimDMAOp (representing a ShimDMA).
    A channel is defined by a direction (i.e., MM2S or S2MM) and an index.

    Example:
    ```
        aie.dma_start("MM2S", 0, ^bd0, ^end)
      ^bd0:
        aie.use_lock(%lock0, "Acquire", 0)
        aie.dma_bd(%buffer : memref<16xf32> offset = 0 len = 16)
        aie.use_lock(%lock0, "Release", 1)
        br ^bd0
      ^end:
        aie.end
    ```

    In place of the index, the channel may be named by an `aie.route_endpoint`
    with a `DMA` bundle on the same tile. `--aie-objectfifo-allocate` picks the
    index along with the route's other channels and writes it here:
    ```
      aie.route_endpoint @in(%tile) DMA
      aie.route from @src to [@in]
      ...
        aie.dma_start(S2MM, @in, ^bd0, ^end)
    ```

    Conceptually, the aie.dma_start operation is a terminator that either passes
    control to a basic block containing DMA operations (through its first successor)
    or to a basic block for another dma_start, to an aie.end operation.

    On a MemTile MM2S channel, the optional `pad_value` attribute (default 0) sets the
    constant value the DMA inserts wherever a BD on this channel applies padding (the pad
    geometry lives per-BD on `aie.dma_bd`). It is a per-channel property in hardware -- one
    `CONSTANT_PAD_VALUE` register per MM2S channel. The value is the raw 32-bit stream word
    inserted for each padded word; for sub-32-bit element types pre-pack it across the word
    (e.g. `0x07070707` to fill an `i8` region with `0x07`). The register is present only on
    targets that provide it (e.g. AIE2P) and only on MM2S channels; the verifier rejects a
    nonzero `pad_value` elsewhere.

    With `core_pushes`, device configuration initializes the descriptors and
    enables the channel without submitting a task. The core must submit work
    using `aie.dma_push_queue`. ObjectFifo `push_queue` lowering uses this mode
    with one unchained descriptor per buffer, so each producer release can
    submit the descriptors for exactly the objects it makes available.
  }];

  let arguments = (ins DMAChannelDir:$channel_dir,
      AnyAttrOf<[ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>,
                 FlatSymbolRefAttr]>:$channel,
      // repeat_count==0 means "do it once" and don't repeat
      DefaultValuedAttr<AIEI32Attr, "0">:$repeat_count,
      DefaultValuedOptionalAttr<AIEI32Attr, "0">:$pad_value,
      // Put the channel into out-of-order mode (S2MM only).
      UnitAttr:$out_of_order,
      // Configure and enable the channel without submitting an initial task.
      // The core submits tasks later with aie.dma_push_queue.
      UnitAttr:$core_pushes);
  let successors = (successor AnySuccessor:$dest, AnySuccessor:$chain);
  let assemblyFormat = [{
    `(` $channel_dir `,` custom<DMAStartChannel>($channel) `,` $dest `,` $chain (`,` `repeat_count` `=` $repeat_count^)? `)` attr-dict
  }];

  let builders = [OpBuilder<(ins "DMAChannelDir":$channel_dir,
                                "int":$channel_index, "int":$repeat_count,
                                "int":$pad_value, "bool":$out_of_order,
                                "mlir::Block *":$dest, "mlir::Block *":$chain),
                            [{
      build($_builder, $_state, channel_dir,
            $_builder.getI32IntegerAttr(channel_index), repeat_count,
            pad_value, out_of_order, /*core_pushes=*/false, dest, chain);
    }]>,
                  OpBuilder<(ins "DMAChannelDir":$channel_dir,
                                "int":$channel_index, "int":$repeat_count,
                                "int":$pad_value, "bool":$out_of_order,
                                "bool":$core_pushes, "mlir::Block *":$dest,
                                "mlir::Block *":$chain),
                            [{
      build($_builder, $_state, channel_dir,
            $_builder.getI32IntegerAttr(channel_index), repeat_count,
            pad_value, out_of_order, core_pushes, dest, chain);
    }]>];

  let extraClassDeclaration = [{
    bool isSend() { return isMM2S(getChannelDir()); }
    bool isRecv() { return isS2MM(getChannelDir()); }
    /// The hardware channel index. A start naming a route endpoint has none
    /// until `--aie-objectfifo-allocate` resolves it.
    int getChannelIndex() {
      auto index = llvm::dyn_cast<mlir::IntegerAttr>(getChannel());
      assert(index && "dma_start still names a route endpoint; run "
                      "--aie-objectfifo-allocate");
      return index.getInt();
    }
    /// The route endpoint naming the channel in place of an index, if any.
    mlir::FlatSymbolRefAttr getEndpoint() {
      return llvm::dyn_cast<mlir::FlatSymbolRefAttr>(getChannel());
    }
    RouteEndpointOp getEndpointOp();
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def AIE_DMAOp
    : AIE_Op<"dma", [ParentOneOf<["MemOp", "MemTileDMAOp", "ShimDMAOp"]>,
                     NoTerminator,
                     DeclareOpInterfaceMethods<InferTypeOpInterface>,
                     DeclareOpInterfaceMethods<
                         OpAsmOpInterface, ["getAsmResultNames"]>]>,
      Results<(outs I1:$valid)> {

  let summary = "An op to describe a set of DMA operations.";

  let arguments = (ins DMAChannelDir:$channel_dir,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$channel_index,
      DefaultValuedAttr<BoolAttr, "true">:$loop,
      // repeat_count==0 means "do it once" and don't repeat
      DefaultValuedAttr<AIEI32Attr, "0">:$repeat_count,
      OptionalAttr<StrAttr>:$sym_name,
      // Region form of aie.dma_start's pad_value; see its semantics there.
      DefaultValuedOptionalAttr<AIEI32Attr, "0">:$pad_value,
      // Put the channel into out-of-order mode (S2MM only).
      UnitAttr:$out_of_order);
  let regions = (region VariadicRegion<SizedRegion<1>>:$bds);
  let assemblyFormat = [{
    `(` $channel_dir `,` $channel_index `)`
    attr-dict ` `
    `[`regions`]`
  }];
  let hasVerifier = 1;

  let extraClassDefinition = [{
    void $cppClass::getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      if (auto name = getOperation()->getAttrOfType<mlir::StringAttr>(
              mlir::SymbolTable::getSymbolAttrName()))
        setNameFn(getResult(), name.str());
    }
  }];
}

def AIE_MemOp
    : AIE_Op<"mem", [TileElement, IsFlowEndPoint, IsCoreTile, HasValidBDs,
                     HasValidDMAChannels, DeclareOpInterfaceMethods<DmaBody>,
                     DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let summary = "Declare a memory op";
  let description = [{
    This operation creates a Memory module that belongs to a tile.
    The region of a MemOp is used to setup the DMAs and Block Descriptors.
    See DMAStartOp and DMABdOp for more concrete examples on DMAs and Block Descriptors.

    Example:
    ```
      m73 = aie.mem(%t73) {
          %srcDma = aie.dma_start("S2MM", 0, ^bd0, ^end)
        ^bd0:
          aie.use_lock(%lock, "Acquire", 0)
          aie.dma_bd(%buf : memref<64xi16> offset = 0 len = 64)
          aie.use_lock(%lock, "Release", 1)
          aie.next_bd ^bd0
        ^end:
          aie.end
      }
    ```
    Create the memory module for tile %t73 and setup one DMA channel and one Buffer Descriptor.
  }];

  let arguments = (ins Index:$tile);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    TileOp getTileOp();
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<MemOp>::getAsmResultNames(setNameFn);
    }
  }];
}

def AIE_MemTileDMAOp
    : AIE_Op<"memtile_dma", [TileElement, IsFlowEndPoint,
                             DeclareOpInterfaceMethods<DmaBody>, IsMemTile,
                             HasValidBDs, HasValidDMAChannels,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let summary = "Declare a memtile_dma op";
  let description = [{
    This operation describes a DMA inside an AIE2 MemTile.
    The region of the op is used to setup the DMAs and Block Descriptors.
    See DMAStartOp and DMABdOp for more concrete examples on DMAs and Block Descriptors.

    This operation is restricted to certain compatible tiles in AIE2 devices:
    xcve2302: row 1
    xcve2802: row 1 and 2

    Example:
    ```
      m73 = aie.memtile_dma(%t71) {
          %srcDma = aie.dma_start("S2MM", 0, ^bd0, ^end)
        ^bd0:
          aie.use_lock(%lock, "Acquire", 0)
          aie.dma_bd(%buf : memref<64xi16> offset = 0 len = 64)
          aie.use_lock(%lock, "Release", 1)
          aie.next_bd ^bd0
        ^end:
          aie.end
      }
    ```
    Create a description for tile `%t73` and setup one DMA channel and one Buffer Descriptor.
  }];

  let arguments = (ins Index:$tile);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $tile `)` regions attr-dict }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    TileOp getTileOp();
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      TileElement::Trait<MemTileDMAOp>::getAsmResultNames(setNameFn);
    }
  }];
}

def AIE_NextBDOp : AIE_Op<"next_bd", [Terminator]> {
  let summary = "The next buffer descriptor";
  let description = [{
    This operation terminates the basic block describing a buffer descriptor inside
    a tile or shim DMA operation.  It references a single following buffer descriptor.
    Note that unlike other terminators (like cf.br), canonicalization should not remove
    the `next_bd` terminator, since it would result in invalid buffer descriptors.

    Example:
    ```
      m73 = aie.mem(%t73) {
          %srcDma = aie.dma_start("S2MM", 0, ^bd0, ^end)
        ^bd0:
          aie.use_lock(%lock, "Acquire", 0)
          aie.dma_bd(%buf : memref<64xi16> offset = 0 len = 64)
          aie.use_lock(%lock, "Release", 1)
          aie.next_bd ^bd0
        ^end:
          aie.end
      }
    ```
  }];

  let successors = (successor AnySuccessor:$dest);

  let assemblyFormat = [{
    $dest attr-dict
  }];
}

def AIE_LockOp
    : AIE_Op<"lock", [TileElement,
                      DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Results<(outs Index)> {
  let summary = "Declare a physical lock";
  let description = [{
    This operation creates a physical lock. For this operation the lockID variable is optional.
    However, if that is the case then the lockID must be assigned using the AIEAssignLockIDs pass.

    Example:
    ```
      %tile33 = aie.tile(3, 3)
      %lck = aie.lock(%tile33, 7)
    ```
    This operation represents a lock that lives in the Memory module of Tile(3, 3) with a lockID of 7

    Case when LockID is not assigned:
      Before AIEAssignLockIDs: `%tile33 = aie.tile(3)`
      After AIEAssignLockIDs: `%tile33 = aie.tile(3, $assigned_value)`
  }];

  let arguments = (ins Index:$tile,
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$lockID,
      OptionalAttr<AIEI32Attr>:$init, OptionalAttr<StrAttr>:$sym_name);

  let assemblyFormat = [{ `(` $tile (`,` $lockID^ )? `)` attr-dict }];

  let extraClassDeclaration = [{
    bool hasName() {
      return bool(getOperation()->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName()));
    }

    mlir::StringAttr name() {
      if (auto attr = getOperation()->getAttrOfType<mlir::StringAttr>(
              mlir::SymbolTable::getSymbolAttrName()))
        return attr;
      emitOpError("does not have '")
          << mlir::SymbolTable::getSymbolAttrName() << "' attribute specified";
      llvm::report_fatal_error("couldn't get name");
    }

    int getLockIDValue() {
      assert(getLockID().has_value() && "Lock has no ID value");
      return getLockID().value();
    }

    TileOp getTileOp();

    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      if (hasName())
        setNameFn(getResult(), name().str());
      else if (TileLike tile = getTileLike()) {
        std::optional<int> col = tile.tryGetCol();
        std::optional<int> row = tile.tryGetRow();
        if (col && row) {
          std::string nameWithoutDialect =
              getOperation()->getName().stripDialect().str();
          setNameFn(getResult(), nameWithoutDialect + "_" +
                std::to_string(*col) + "_" +
                std::to_string(*row));
        }
      }
    }
  }];

  let builders = [OpBuilder<
                      (ins "mlir::Value":$tile, "int":$lockID, "int":$init), [{
      build($_builder, $_state,
        $_builder.getIndexType(),
        tile,
        $_builder.getI32IntegerAttr(lockID),
        $_builder.getI32IntegerAttr(init),
        nullptr
      );
    }]>,
                  OpBuilder<(ins "mlir::Value":$tile, "int":$init), [{
      build($_builder, $_state,
        $_builder.getIndexType(),
        tile,
        /*lockID=*/nullptr,
        $_builder.getI32IntegerAttr(init),
        nullptr
      );
    }]>];
  let hasVerifier = 1;
}

def AIE_UseLockOp : AIE_Op<"use_lock", []> {
  let summary = "acquire/release lock op";
  let description = [{
    This operation uses a lock.
    AIE1 locks are binary locks while AIE2 locks are counting semaphores
    without an inherent acquire/release characteristic.
    This operation must appear in a parent op where the tile can be determined
    (A CoreOp, a ShimDMAOp, a MemOp, or a MemTileDMAOp).
    The behavior of this operation is dependent on `action`:
    - Acquire: blocks execution until the lock is set to `value`.
    - AcquireGreaterEqual (only AIE2): blocks execution until the lock is set to `value` or greater.
      Then, the value of the lock is decremented by `value`.
    - Release: In AIE1, set the lock to `value`.
      In AIE2, increment the lock by `value`.

    The lock value is always given as an `i32` SSA `value` operand. Passes that
    need a compile-time constant obtain it via `getConstantValue()`, which
    expects the operand to be defined by an `arith.constant` and fails
    otherwise.
  }];

  let arguments = (ins Index:$lock, LockAction:$action, I32:$value,
      OptionalAttr<LockBlocking>:$blocking,
      DefaultValuedOptionalAttr<BoolAttr, "true">:$acq_en);

  let assemblyFormat = [{
    `(` $lock `,` $action `,` $value (`,` $blocking^)? `)` attr-dict
  }];

  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let builders =
      [OpBuilder<(ins "mlir::Value":$lock, "xilinx::AIE::LockAction":$action,
                     "int32_t":$value),
                 [{
      auto constant = mlir::arith::ConstantOp::create(
          $_builder, $_state.location, $_builder.getI32Type(),
          $_builder.getI32IntegerAttr(value));
      build($_builder, $_state, lock, action, constant, /*blocking=*/nullptr);
    }]>,
       OpBuilder<(ins "mlir::Value":$lock, "xilinx::AIE::LockAction":$action,
                     "mlir::Value":$value),
                 [{
      build($_builder, $_state, lock, action, value, /*blocking=*/nullptr);
    }]>];

  let extraClassDeclaration = [{
    bool acquire() { return (getAction() == LockAction::Acquire); }
    bool acquireGE() { return (getAction() == LockAction::AcquireGreaterEqual); }
    bool release() { return (getAction() == LockAction::Release); }
    // Returns the compile-time constant lock value when `value` is defined by
    // an arith.constant; otherwise emits an op error and returns failure.
    mlir::FailureOr<int32_t> getConstantValue();
    int getTimeout() {
      // LockBlocking is an EnumAttr.
      if (auto val = getBlocking())
        return (int)*val;
      return 1;
    }
    LockOp getLockOp() {
      return llvm::cast<xilinx::AIE::LockOp>(getLock().getDefiningOp());
    }
  }];
}

def AIE_BufferOp
    : AIE_Op<
          "buffer", [TileElement, IsTileWithMemory,
                     DeclareOpInterfaceMethods<BufferLike, ["getBufferTile"]>]>,
      Results<(outs AnyMemRef)> {
  let summary = "Declare a buffer";
  let description = [{
    This operation instantiates a buffer that belongs to a Memory Module of a tile.

    Example:
    ```
      %tile33 = aie.tile(3, 3)
      %buf = aie.buffer(%tile33) : memref<256xi64>
    ```
    This operation represents a buffer in tile (3, 3) of 256 elements, each a 64-bit integer.

    `mem_bank` pins the buffer to one memory bank of that tile. The pin is a
    hard constraint: if the bank cannot hold the buffer, the allocator reports
    an error rather than placing it elsewhere.

    `core_data` marks the extent that holds the core's own .data, .rodata and
    .bss, which `aie-assign-buffer-addresses` creates from the core's
    `data_size`. It names no symbol, and a core has at most one: the region is
    one extent.

    `bank_reserved` marks space held in the bank named by `mem_bank` for the
    static data a kernel pins there. It too names no symbol, but unlike
    `core_data` there is one per bank the core pins to, created from the
    core's `measured_bank_sizes`.

    `measured_data_ranges` holds the tile-relative extents a prebaked
    `elf_file` core already occupies, as address/size pairs. A compiled core
    records sizes instead, because its addresses are chosen after the measure;
    a prebaked one has them already, so the pass pins buffers around the
    extents rather than reserving room of its own.

    `resident` names a module-level `memref.global` whose data this buffer
    stays resident for, across a later configuration that reuses it without a
    resetting reload, or through one on a device whose reset keeps data memory
    (npu2); its type must match the buffer's. `aie-place-tiles`
    gives every buffer resident for one global the same tile and address (the
    one a buffer names, else the highest free one on the tile), and gives
    every other device with that tile a buffer resident for it too, so no
    buffer of its own lands on those bytes.

    `alias_of` makes the buffer a view of another buffer on its tile, at byte
    `alias_offset` into it: it takes no memory of its own, and
    `aie-assign-buffer-addresses` gives it the other's address plus the
    offset. A core reaching a run of a buffer past its first element through
    such a buffer sees a plain memref, as a kernel's pointer arguments take.

    ```
      %pool = aie.buffer(%tile) {sym_name = "pool"} : memref<96xbf16>
      %mid = aie.buffer(%tile) {sym_name = "pool_at_64", alias_of = @pool,
                                alias_offset = 64 : i32} : memref<32xbf16>
    ```
  }];

  let arguments = (ins Index:$tile, OptionalAttr<StrAttr>:$sym_name,
      OptionalAttr<AIEI32Attr>:$address,
      OptionalAttr<ElementsAttr>:$initial_value,
      OptionalAttr<AIEI32Attr>:$mem_bank, UnitAttr:$core_data,
      UnitAttr:$bank_reserved, DefaultValuedAttr<BoolAttr, "true">:$aligned,
      OptionalAttr<FlatSymbolRefAttr>:$resident,
      OptionalAttr<FlatSymbolRefAttr>:$alias_of,
      OptionalAttr<AIEI32Attr>:$alias_offset);

  let results = (outs AnyMemRef:$buffer);
  let assemblyFormat = [{
    `(` $tile `)`
    attr-dict `:` type($buffer)
    custom<BufferInitialValue>(ref(type($buffer)), $initial_value)
  }];
  let hasVerifier = 1;

  // One builder defaulting every attribute; the flags are plain bools, as a
  // default argument cannot use $_builder to make an attribute.
  let skipDefaultBuilders = 1;
  // clang-format off
  let builders = [
    OpBuilder<(ins "::mlir::Type":$buffer, "::mlir::Value":$tile,
              CArg<"::mlir::StringAttr", "{}">:$sym_name,
              CArg<"::mlir::IntegerAttr", "{}">:$address,
              CArg<"::mlir::ElementsAttr", "{}">:$initial_value,
              CArg<"::mlir::IntegerAttr", "{}">:$mem_bank,
              CArg<"bool", "false">:$core_data,
              CArg<"bool", "false">:$bank_reserved,
              CArg<"bool", "true">:$aligned,
              CArg<"::mlir::FlatSymbolRefAttr", "{}">:$resident),
             [{
      $_state.addOperands(tile);
      $_state.addTypes(buffer);
      Properties &props = $_state.getOrAddProperties<Properties>();
      props.sym_name = sym_name;
      props.address = address;
      props.initial_value = initial_value;
      props.mem_bank = mem_bank;
      if (core_data)
        props.core_data = $_builder.getUnitAttr();
      if (bank_reserved)
        props.bank_reserved = $_builder.getUnitAttr();
      props.aligned = $_builder.getBoolAttr(aligned);
      props.resident = resident;
    }]>
  ];
  // clang-format on

  let extraClassDeclaration = [{
    bool hasName() {
      return bool(getOperation()->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName()));
    }

    mlir::StringAttr name() {
      if (auto attr = getOperation()->getAttrOfType<mlir::StringAttr>(
              mlir::SymbolTable::getSymbolAttrName()))
        return attr;
      emitOpError("does not have '")
          << mlir::SymbolTable::getSymbolAttrName() << "' attribute specified";
      llvm::report_fatal_error("couldn't get name");
    }

    TileOp getTileOp();
    // Return the number of bytes that need to be allocated for this buffer.
    int64_t getAllocationSize();
    /// For a core_data or bank_reserved buffer, the measured alignment of the
    /// core sections it holds (CoreOp::getSectionAlignment); otherwise 1.
    int64_t getSectionAlignment();
    void getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      if (hasName())
        setNameFn(getResult(), name().str());
      else if (TileLike tile = getTileLike()) {
        std::optional<int> col = tile.tryGetCol();
        std::optional<int> row = tile.tryGetRow();
        if (col && row) {
          std::string nameWithoutDialect =
              getOperation()->getName().stripDialect().str();
          setNameFn(getResult(), nameWithoutDialect + "_" +
                std::to_string(*col) + "_" +
                std::to_string(*row));
        }
      }
    }
  }];
}

def AIE_ExternalBufferOp
    : AIE_Op<"external_buffer", [BufferLike,
                                 DeclareOpInterfaceMethods<
                                     OpAsmOpInterface, ["getAsmResultNames"]>]>,
      Results<(outs AnyMemRef)> {
  let summary = "Declare a buffer in external memory";
  let description = [{
    This operation represents a buffer that exists in some physical
    location in a device, most likely external memory. The exact address
    of the external buffer is passed by the mlir_aie_external_set_addr()
    and mlir_aie_external_set_addr_myBuffer_ functions in the associated
    .cpp test file.

    These external buffers are used within the buffer descriptors of a
    shim_dma, i.e., within AIE_DMABdOp operations of a AIE_ShimDMAOp.

    Example:
    ```
      %buf = aie.external_buffer : memref<256xi64>
    ```
    This operation represents an external buffer.
  }];

  let arguments = (ins OptionalAttr<StrAttr>:$sym_name,
      OptionalAttr<AIEI64Attr>:$address);

  let results = (outs AnyMemRef:$buffer);
  let assemblyFormat = [{ attr-dict `:` type($buffer) }];

  let extraClassDeclaration = [{
    bool hasName() {
      return bool(getOperation()->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName()));
    }

    mlir::StringAttr name() {
      if (auto attr = getOperation()->getAttrOfType<mlir::StringAttr>(
              mlir::SymbolTable::getSymbolAttrName()))
        return attr;
      emitOpError("does not have '")
          << mlir::SymbolTable::getSymbolAttrName() << "' attribute specified";
      llvm::report_fatal_error("couldn't get name");
    }
  }];

  let extraClassDefinition = [{
    void $cppClass::getAsmResultNames(::mlir::OpAsmSetValueNameFn setNameFn) {
      if (hasName())
        setNameFn(getResult(), name().str());
    }
  }];
}

def AIE_EventOp : AIE_Op<"event", []> {
  let summary = "Event instruction";
  let description = [{
    Event instruction.
  }];
  let arguments =
      (ins ConfinedAttr<AIEI32Attr, [IntMinValue<0>, IntMaxValue<1>]>:$val);
  let results = (outs);
  let assemblyFormat = [{
    `(` $val `)` attr-dict
  }];
}

def AIE_DmaPushQueueOp : AIE_Op<"dma_push_queue", [HasAncestor<"CoreOp">]> {
  let summary = "Enqueue a DMA task from the core on the same tile";
  let description = [{
    Enqueues a task on the specified DMA `channel` and `direction` of the
    enclosing core's tile. This operation submits work to an already configured
    channel; it does not configure buffer descriptors or wait for completion.

    In normal mode, `bd_id` selects the first descriptor of the task's BD
    chain. The task executes the chain `repeat_count + 1` times. In
    `out_of_order` mode (S2MM only), each incoming packet selects its receiving
    descriptor through the packet header, and the task accepts
    `repeat_count + 1` objects. The hardware ignores `bd_id` in that mode.

    An out-of-order channel stops receiving when it has consumed all queued
    tasks. Additional pushes are needed to continue receiving. A cyclic BD
    chain in normal mode can instead continue without further core-issued
    pushes.

    The target's `getDmaTaskQueueDepth()` gives the queue capacity. Pushing
    onto a full queue discards the task and sets the sticky overflow bit,
    which can leave the program waiting for a transfer that will never run.
    Use `aie.dma_poll_for_queue_space` before pushing unless queue space is
    guaranteed by the program's synchronization.

    The program must avoid circular dependencies: if the core blocks waiting
    for a DMA transfer before submitting the task needed to complete that
    transfer, neither can progress. Queue-space polling does not resolve such
    dependencies.

    Lowering emits processor-bus register writes and sets `processor_bus` on
    the enclosing `aie.core`, so device configuration enables the bus before
    the core starts.

    Before hardware BD IDs are assigned, `bd_tag` can reference a descriptor's
    temporary `bd_tag` instead of specifying `bd_id`. Exactly one of `bd_id`
    and `bd_tag` must be present. `--aie-assign-bd-ids` replaces this reference
    with the descriptor's hardware ID before register-access lowering.
  }];
  let arguments = (ins DMAChannelDir:$direction,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$channel,
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>>:$bd_id,
      // Reference to a descriptor's temporary bd_tag. --aie-assign-bd-ids
      // resolves it to bd_id and removes bd_tag from this operation.
      OptionalAttr<AIEI32Attr>:$bd_tag,
      // Encodes one less than the number of chain executions, or received
      // objects in out-of-order mode. Zero requests one execution/object.
      DefaultValuedAttr<AIEI32Attr, "0">:$repeat_count, UnitAttr:$out_of_order);
  let results = (outs);
  let assemblyFormat = [{
    `(` $direction `:` $channel `)` (`bd_id` $bd_id^)? attr-dict
  }];
  let hasVerifier = 1;
}

def AIE_DmaPollForQueueSpaceOp
    : AIE_Op<"dma_poll_for_queue_space", [HasAncestor<"CoreOp">]> {
  let summary = "Poll a DMA task queue on the core's tile until it has space";
  let description = [{
    Repeatedly reads the task-queue status of the specified DMA `channel` and
    `direction` on the enclosing core's tile. Returns when the number of
    queued tasks is below the target's queue capacity. The core performs no
    other work while this operation waits.

    This operation neither enqueues a task nor reserves a queue slot. If
    another issuer can push to the same queue between this poll and a later
    push, the program must synchronize those issuers separately.

    Lowering emits a loop containing processor-bus register reads and sets
    `processor_bus` on the enclosing `aie.core`, so device configuration
    enables the bus before the core starts.
  }];
  let arguments = (ins DMAChannelDir:$direction,
      ConfinedAttr<AIEI32Attr, [IntMinValue<0>]>:$channel);
  let results = (outs);
  let assemblyFormat = [{
    `(` $direction `:` $channel `)` attr-dict
  }];
  let hasVerifier = 1;
}

def AIE_GetStreamOp : AIE_Op<"get_stream", [HasParent<"CoreOp">]> {
  let summary = "An op to read from a stream channel/port of a switchbox";
  let description = [{
    An op to read from a stream channel/port of a switchbox.

    `channel` selects the core's input stream, and the result type selects
    the access width. Before AIE4 the result is i32, f32 or i128. On AIE4 it
    is a fixed rank-1 vector<16xi32> (512 bits) or vector<32xi32> (1024 bits),
    read from stream 0 or 1: a read blocks until 16 or 32 words are available
    or TLAST ends the transfer, and a short transfer is zero-padded. AIE4
    scalar reads need load-FIFO state, which this op does not model.
  }];

  let arguments = (ins AnyInteger:$channel);
  let results =
      (outs AnyTypeOf<[F32, I32, I<128>,
                       VectorOfLengthAndType<[16, 32], [I32]>]>:$stream_value);

  let assemblyFormat = [{
    `(` $channel `:` type($channel) `)` attr-dict `:` type($stream_value)
  }];

  let extraClassDeclaration = [{
    bool isWideStream() { return getStreamValue().getType().isInteger(128); }
    bool isFloatStream() {
      return llvm::isa<mlir::FloatType>(getStreamValue().getType());
    }
  }];

  let hasVerifier = 1;
}

def AIE_PutStreamOp : AIE_Op<"put_stream", [HasParent<"CoreOp">]> {
  let summary = "An op to write to a stream channel/port of a switchbox";
  let description = [{
    An op to write to a stream channel/port of a switchbox.

    Before AIE4 the value is i32, f32 or i128. On AIE4, channel 0 is the
    only output stream, and the value is i32, a fixed rank-1 vector<8xi32>
    (256 bits) or vector<16xi32> (512 bits). An AIE4 write appends to the
    output buffer without asserting TLAST. Data is sent in 512-bit units; a
    partial unit stays buffered until later writes complete it.
  }];

  let arguments = (ins AnyInteger:$channel,
      AnyTypeOf<[F32, I32, I<128>,
                 VectorOfLengthAndType<[8, 16], [I32]>]>:$stream_value);

  let assemblyFormat = [{
    `(` $channel `:` type($channel) `,` $stream_value `:` type($stream_value) `)` attr-dict
  }];

  let extraClassDeclaration = [{
    bool isWideStream() { return getStreamValue().getType().isInteger(128); }
    bool isFloatStream() {
      return llvm::isa<mlir::FloatType>(getStreamValue().getType());
    }
  }];

  let hasVerifier = 1;
}

def AIE_CascadeFlowOp : AIE_Op<"cascade_flow", []> {
  let arguments = (ins Index:$source_tile, Index:$dest_tile);
  let summary = "A cascade connection between tiles";
  let description = [{
    The `aie.cascade_flow` operation represents a cascade connection between two tile operations
    (`aie.tile` or `aie.logical_tile`). During lowering, this is replaced by `aie.configure_cascade`
    operations for each tile based on their relative placement to one another.

    Example:
    ```
      %tile03 = aie.tile(0, 3)
      %tile13 = aie.tile(1, 3)
      aie.cascade_flow(%tile03, %tile13)
    ```

    With logical tiles (placement pass will assign cascadable position):
    ```
      %core1 = aie.logical_tile<CoreTile>(?, ?)
      %core2 = aie.logical_tile<CoreTile>(?, ?)
      aie.cascade_flow(%core1, %core2)
    ```
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    `(` $source_tile `,` $dest_tile `)` attr-dict
  }];
  let extraClassDeclaration = [{
    TileLike getSourceTileLike();
    TileLike getDestTileLike();
    TileOp getSourceTileOp();
    TileOp getDestTileOp();
  }];
}

def AIE_ConfigureCascadeOp
    : AIE_Op<"configure_cascade", [HasParent<"DeviceOp">]> {
  let summary = "An op to configure the input and output directions of the "
                "cascade for a single AIE tile";
  let description = [{
    An operation to configure the cascade on a single tile in both the input and the output
    directions.

    Example:
    ```
      %tile00 = aie.tile(1, 3)
      aie.configure_cascade(%tile00, West, East)
    ```
    Configures the input cascade port of %tile00 to the West direction, and the output port to the East direction.
  }];
  let arguments = (ins Index:$tile, CascadeDir:$inputDir,
      CascadeDir:$outputDir);
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat =
      [{ `(` $tile `,` $inputDir `,` $outputDir `)` attr-dict }];
}

def AIE_GetCascadeOp
    : AIE_Op<"get_cascade", []>,
      Results<(outs AnyTypeOf<[AnyInteger, AnyFloat,
                               AnyVectorOfAnyRank]>:$cascade_value)> {
  let summary = "An op to read from a cascading stream from a neighboring core";
  let description = [{
    An op to read from a cascading stream from a neighboring core.
    The result type of this operation must have a size that matches the cascade size,
    which is architecture-dependent. e.g. AIE1: i384 or vector<8xi48>  AIE2: i512 or vector<16xi32>
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{ `(` `)` attr-dict `:` type($cascade_value) }];
}

def AIE_PutCascadeOp : AIE_Op<"put_cascade", []> {
  let summary = "An op to write to a cascading stream from a neighboring core";
  let description = [{
    An op to write to a cascading stream from a neighboring core.
    The argument type of this operation must have a size that matches the cascade size,
    which is architecture-dependent. e.g. AIE1: i384 or vector<8xi48>  AIE2: i512 or vector<16xi32>
  }];

  let arguments = (ins AnyTypeOf<[AnyInteger, AnyFloat,
                                  AnyVectorOfAnyRank]>:$cascade_value);
  let hasVerifier = 1;
  let assemblyFormat =
      [{ `(` $cascade_value `:` type($cascade_value) `)` attr-dict }];
}

//============================================================================//
// Symbolic routes
//============================================================================//

def AIE_RouteEndpointOp
    : AIE_Op<"route_endpoint", [HasParent<"DeviceOp">, AIESymbol,
                                DeclareOpInterfaceMethods<RouteEndpoint>]> {
  let summary = "A symbolic name for a channel on a tile";
  let description = [{
    Names a channel on a tile so an `aie.route` can refer to it by symbol.
    Because the route names the symbol rather than a channel index,
    `--aie-objectfifo-allocate` is free to pick the index, and the route can be
    written before that decision is made.

    `bundle` says what kind of port it is. A `DMA` bundle names a DMA channel
    the design programs itself, so allocation only picks its index:
    - On a shim tile the host runtime programs it. With `fifoName` set, the
      chosen channel is recorded as an `aie.shim_dma_allocation` named
      `{fifoName}__shim_alloc`, and every use of this symbol is renamed to it.
    - On any tile, an `aie.dma_start` in the tile's DMA program, or an
      `aiex.dma_configure_task_for` in the runtime sequence, may name this
      symbol in place of a channel index. Allocation rewrites both to the
      index it picked.

    A `Core` bundle names a core's stream port, which the core reads and writes
    directly and which needs no DMA. Setting `channelIndex` pins the channel
    instead of leaving it to allocation.

    Allocation assigns these after the channels objectFIFOs use. On a tile
    whose BD ids are split between channels (a MemTile's by channel parity), it
    picks the free channel whose BDs have the most room left after the other
    channels' programs and runtime tasks.

    Example:
    ```
      aie.route_endpoint @in(%shim) DMA {fifoName = "in"}
      aie.route_endpoint @out(%tile) Core {channelIndex = 0}
      aie.route_endpoint @b_in(%memtile) DMA
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$tile,
      WireBundle:$bundle, OptionalAttr<AIEI32Attr>:$channelIndex,
      OptionalAttr<PacketInfoAttr>:$packet,
      // If lowered from a high-level ObjectFifo, the name of that fifo.
      // Used to group ops lowered by the same ObjectFifo.
      OptionalAttr<StrAttr>:$fifoName,
      // On a shim input, the outputs whose progress proves it consumed; see
      // #aie.consumed_by. Allocation moves it to the shim_dma_allocation.
      OptionalAttr<ConsumedByArrayAttr>:$consumed_by);

  let assemblyFormat = [{
    $sym_name `(` $tile `)` $bundle attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The tile op backing this op's tile operand; placed or logical.
    TileLike getTileLike();
  }];
}

def AIE_RouteOp : AIE_Op<"route", [HasParent<"DeviceOp">]> {
  let summary = "A stream connection between endpoints named by symbol";
  let description = [{
    Connects the source endpoints to the destination endpoints they feed,
    naming each by symbol. Several destinations mean a broadcast: one source
    channel feeding them all. Several sources mean a fan-in: their packets
    share one destination channel, which fills its objects in arrival order,
    so a fan-in is packet-switched and every end moves one object of the same
    size. An endpoint is named by one route unless packet routes share it, as
    below.

    Any op implementing `RouteEndpoint` may be an end of a route:
    `aie.route_endpoint` and `aie.objectfifo.dma_endpoint`.

    `--aie-objectfifo-allocate` assigns a channel to each endpoint, emits the
    corresponding `aie.flow` or `aie.packet_flow`, and consumes this op.

    `packet` routes the connection as an `aie.packet_flow` instead, sharing the
    stream with every other packet flow rather than reserving a circuit for it.
    It is the same `#aie.packet_info` the endpoints and buffer descriptors end
    up carrying: with `pkt_id` set it pins the header the sources stamp, without
    it `--aie-assign-packet-ids` picks an id no other flow is using.
    `keep_pkt_header` keeps each packet's header at the destinations, as on
    `aie.packet_flow`. Circuit- and packet-switched routes coexist in one
    device.

    Packet routes that name the same endpoint, all as source or all as
    destination, share its one channel: several routes merge into one
    receiving channel, or one channel sends several ids. A shared source's BDs
    state each packet's header themselves, so its routes pin `pkt_id`.

    Example:
    ```
      aie.route from @src to [@dst0, @dst1]
      aie.route from @src to [@dst] {packet = #aie.packet_info<>}
      aie.route from [@src0, @src1] to [@dst] {packet = #aie.packet_info<pkt_id = 3>}
    ```
  }];

  let arguments = (ins FlatSymbolRefArrayAttr:$sources,
      FlatSymbolRefArrayAttr:$destinations,
      OptionalAttr<PacketInfoAttr>:$packet, UnitAttr:$keep_pkt_header);

  let assemblyFormat = [{
    `from` custom<RouteSources>($sources) `to` $destinations attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    auto getSourceNames() {
      return getSources().getAsValueRange<mlir::FlatSymbolRefAttr>();
    }
    auto getDestinationNames() {
      return getDestinations().getAsValueRange<mlir::FlatSymbolRefAttr>();
    }
    bool namesAsSource(llvm::StringRef name) {
      return llvm::is_contained(getSourceNames(), name);
    }
    bool namesAsDestination(llvm::StringRef name) {
      return llvm::is_contained(getDestinationNames(), name);
    }
    /// Several sources share the destination channel.
    bool isFanIn() { return getSources().size() > 1; }
  }];
}

def AIE_ShimDMAAllocationOp
    : AIE_Op<"shim_dma_allocation", [HasParent<"DeviceOp">, AIESymbol]> {
  let summary = "Runtime allocation information for a single shim DMA";
  let description = [{
    This op exists for cases where shim_dma configuration is performed outside of MLIR-AIE
    and hence there is no appropriate dma_start operation to indicate which channel is being
    used and on which shim tile the shim_dma is.

    It contains attributes for the sym_name of an operation which generated the shim DMA,
    for the DMAChannelDir and channel index, and a reference to the shim tile.

    Example:
    ```
      %tile00 = aie.tile(0, 0)
      %tile02 = aie.tile(0, 2)
      aie.objectfifo @of_in_0 (%tile00, { %tile02 }, 2) : !aie.objectfifo<memref<64xi16>>
    ```
    could produce the following allocation info (channel direction MM2S, channel index 1, on tile %tile00):
    ```
      aie.shim_dma_allocation @of_in_0 (%tile00, MM2S, 1)
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$tile,
      DMAChannelDir:$channel_dir, AIEI64Attr:$channel_index,
      // If this is set we are using the PLIO in this ShimTile
      DefaultValuedAttr<BoolAttr, "false">:$plio,
      OptionalAttr<PacketInfoAttr>:$packet,
      // On an input, the outputs whose progress proves it consumed; see
      // #aie.consumed_by.
      OptionalAttr<ConsumedByArrayAttr>:$consumed_by,
      // On an input sending out of order, the receiving descriptors its
      // packets may name: as tags from aie-objectfifo-allocate, and as the
      // descriptors' hardware ids once aie-assign-bd-ids resolves them.
      OptionalAttr<DenseI32ArrayAttr>:$out_of_order_tags,
      OptionalAttr<DenseI32ArrayAttr>:$out_of_order_ids);

  let results = (outs);

  let assemblyFormat = [{
    $sym_name `(` $tile `,` $channel_dir `,` $channel_index (`,` $packet^)? `)` attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    // getTileOp() returns null until a logical tile has been placed.
    TileOp getTileOp();
    static ::xilinx::AIE::ShimDMAAllocationOp getForSymbol(::xilinx::AIE::DeviceOp device, ::llvm::StringRef symbol);
  }];
}

def AIE_ObjectFifoRearmBindingOp
    : AIE_Op<"objectfifo_rearm_binding", [HasParent<"DeviceOp">, AIESymbol,
                                          AttrSizedOperandSegments]> {
  let summary =
      "Resident re-arm binding for an objectFIFO's core/mem DMA channels";
  let description = [{
    Runtime re-arm information for a single objectFIFO, generalizing
    `aie.shim_dma_allocation` to the core and mem tile endpoints.

    `aie.objectfifo_stateful_transform` erases the `aie.objectfifo` op and
    rewrites every remaining `@fifo` use to the fifo's `@fifo__shim_alloc`
    (shim endpoint only). That loses the core/mem channels + locks that a
    resident re-arm (`aiex.dma_channel_reset_for`) needs, and for a
    core-to-core fifo there is no shim allocation at all. To keep that
    information resolvable in the later runtime-sequence lowering, the transform
    emits this op (on demand, only for fifos actually targeted by a
    `aiex.dma_channel_reset_for`) recording the fifo's non-shim DMA endpoints and
    its producer/consumer locks.

    Each non-shim DMA endpoint is one `channel_tiles` operand paired positionally
    with `channel_dirs` (0 = S2MM, 1 = MM2S) and `channel_indices`. Each lock is
    one `locks` operand paired positionally with `lock_inits` (the initial lock
    value the fifo was armed with: producer = (numElem - init) * repeat, consumer
    = init * repeat).

    `head_bd_ids` and `repeat_counts` carry, positionally per `channel_tiles`
    endpoint, the resident channel's head buffer-descriptor id and its (already
    N-1 biased) START_QUEUE repeat count -- everything the re-arm re-push needs.
    They are optional because the head BD id is not known until
    `--aie-assign-bd-ids` runs: that pass populates both here (reading them off
    the resident `aie.mem` / `aie.memtile_dma` chain once, at the point the ids
    are assigned) so the later `aiex.dma_channel_reset_for` lowering reads them
    straight off this op rather than re-scanning the objectFIFO-emitted chain. A
    hand-authored binding may set them directly, in which case
    `--aie-assign-bd-ids` leaves them untouched; this keeps the op usable without
    any objectFIFO code behind it.

    Example:
    ```
      aie.objectfifo_rearm_binding @of_rearm channels(%core_tile : index)
        locks(%prod_lock, %cons_lock : index, index) {
          channel_dirs = array<i32: 0>, channel_indices = array<i32: 0>,
          lock_inits = array<i32: 2, 0>,
          head_bd_ids = array<i32: 5>, repeat_counts = array<i32: 0> }
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Variadic<Index>:$channel_tiles,
      Variadic<Index>:$locks, DenseI32ArrayAttr:$channel_dirs,
      DenseI32ArrayAttr:$channel_indices, DenseI32ArrayAttr:$lock_inits,
      OptionalAttr<DenseI32ArrayAttr>:$head_bd_ids,
      OptionalAttr<DenseI32ArrayAttr>:$repeat_counts);

  let results = (outs);

  let assemblyFormat = [{
    $sym_name
    `channels` `(` ($channel_tiles^ `:` type($channel_tiles))? `)`
    `locks` `(` ($locks^ `:` type($locks))? `)` attr-dict
  }];

  let hasVerifier = 1;
}

def AIE_ObjectFifoCreateOp
    : AIE_Op<"objectfifo", [HasParent<"DeviceOp">, AIESymbol]> {
  let summary = "Create a circular buffer or channel between two tiles";
  let description = [{
    The `aie.objectFifo` operation creates a circular buffer established between a producer and one or
    more consumers, which are `aie.tile` operations. The `aie.objectFifo` instantiates the given number of
    buffers (of given output type) and their locks in the Memory Module of the appropriate tile(s) after
    lowering, based on tile-adjacency. These elements represent the conceptual depth of the `objectFifo` or,
    more specifically, of its object pool.

    For the producer and for each consumer, a different size (i.e., element number) can be specified as an
    array of integer values, each that end's pool exactly, the producer's included. An entry of 0 is spread
    by the end's acquires as a single size is: a core's end keeps its largest acquire plus one (a shim or
    mem tile end, which no core reaches, needs a size). Ends sharing a memory module share one pool of the
    largest. A single size is the conceptual depth, spread over the ends. The one exception to exact: on an
    out-of-order fifo an entry is floored as a single size of that value is, at one more than its core's
    largest acquire, which keeps a shared out-of-order channel from stalling on a full pool.

    This operation is then converted by the `--aie-objectfifo-allocate` into `aie.buffer`s and their associated
    `aie.locks`. The pass also establishes Flow and DMA operations between the producer and consumer tiles if they are
    not adjacent.

    1-to-1 tile example:
    ```
      aie.objectfifo @of1 (%tile12, { %tile23 }, 4 : i32) : !aie.objectfifo<memref<16xi32>>
    ```
    This operation creates an `objectFifo` between `%tile12` and `%tile23` of 4 elements, each a buffer of 16 32-bit integers.
    Note: If there are no `ObjectFifoAcquireOps` corresponding to this `objectFifo` on the cores of `%tile12` and `%tile23`,
    then the depths of the object pools on each tile will be 4, as specified. Otherwise, the cores are scanned and the
    highest number of acquired elements (+1 for prefetching) will be used instead, to ensure minimal resource usage.

    1-to-2 tiles broadcast example:
    ```
      aie.objectfifo @of2 (%tile12, { %tile13, %tile23 }, 4 : i32) : !aie.objectfifo<memref<16xi32>>
    ```
    This operation creates an `objectFifo` between `%tile12` and tiles `%tile13`, `%tile23` of 4 elements, each a buffer of x16
    32-bit integers.

    1-to-2 tiles broadcast with explicit sizes example:
    ```
      aie.objectfifo @of3 (%tile12, { %tile13, %tile23 }, [2, 3, 4]) : !aie.objectfifo<memref<16xi32>>
    ```
    This operation creates an `objectFifo` between `%tile12`, `%tile13` and `%tile23`. The depths of the `objectFifo` object pool
    at each tile are respectively 2, 3 and 4 for tiles `%tile12`, `%tile13` and `%tile23`. This overrides the depth analysis
    specified in the first example.

    #### Data Layout Transformations on AIE-ML devices

    On AIE-ML devices, objectFifos can also apply data layout transformations by
    using the DMAs n-dimensional address generation scheme. Two transformations
    can be applied for an objectFifo: one on the producer side, given by a
    `dimensionsToStream` attribute, and one transformation on the consumer side, given by
    a `dimensionsFromStream` attribute. See the `DMABDOp` documentation for a description
    of strides and sizes. The `dimensionsToStream` and `dimensionsFromStream` optional attributes
    are given directly following the producer or consumer tile declaration.
    Different transformations can be specified for each consumer. See example
    below.

    Note that using data layout transformations will cause DMAs to be used even
    between adjacent tiles whose objectFifos would otherwise use shared memory.

    Further note that data layout transforms always apply at a granularity of
    `i32`s, irrespective of the used `memref` data type. This is an
    architectural requirement. Hence, a stride of 4 always expresses 4 `i32`s,
    i.e. 16 bytes.

    `dimensionsToStream` walks one object, except on the output of a 1:1
    `aie.objectfifo.link` at a MemTile, where it may walk the whole stream of
    input objects to cut overlapping windows; `padDimensions` on its outer
    dimension then counts zero objects ahead of and behind the stream. See
    `ObjectFifoLinkOp`.

    The following example shows an objectFifo which transposes a 16x16 matrix of
    `i32`s on the producer side using strides and sizes. No transformation is
    applied on the consumer side of `%tile13` (in this case the `fromStream`
    attribute may also be left off), and a transformation on `%tile23` first gives
    all even indices from the stream, followed by all odd indices:

    ```
      aie.objectfifo @of4 (%tile12 dimensionsToStream [<16, 1>, <16, 16>, <1,1>],
                           {
                            %tile13 dimensionsFromStream [],
                            %tile23 dimensionsFromStream [<2, 1>, <128, 2>]
                           }, 2 : i32
                          ) : !aie.objectfifo<memref<256xi32>>
    ```

    The behavior of the objectFifo is further controlled by optional parameters.
    Senders replicate each object `repeat_count` times before moving on to the
    next one. When `repeat_count == 1`, each object is transferred once.

    For bounded execution, `iter_count` states how many times each end cycles
    through all of its buffers. The total number of objects transferred is
    `iter_count * elemNumber * repeat_count`, which for `repeat_count == 1`
    simplifies to `iter_count * elemNumber`.

    #### Transport and end ports

    `transport` names the path the objects take (`#aie.transport`), and
    `prod_port` and `cons_ports` name what drives each end (`#aie.end_port`):
    a DMA channel, pinned or left to allocation, or a core stream port. Leaving
    `transport` absent (auto) never sets `packet` on the fifo itself, but
    allocation may still put packet headers on the routes it gives a shim
    channel shared between transfers that are never in flight together.

    ```
      aie.objectfifo @of5 (%tile12, { %tile33 }, 2 : i32)
          {transport = #aie.transport<dma, packet = #aie.packet_info<>>,
           prod_port = #aie.end_port<DMA : 1>}
          : !aie.objectfifo<memref<16xi32>>
    ```

    With `out_of_order = true` in `transport`, the sender sets each packet's
    `out_of_order_id` to select a receiving buffer descriptor. The S2MM channel
    uses that ID instead of advancing through a fixed BD chain, allowing
    multiple packet FIFOs to share the channel. Packet transport is required.
    The current lowering requires matching descriptor counts and object byte
    sizes at the sending and receiving pools. Broadcast destinations receive
    matching hardware BD IDs; conflicting explicit IDs are rejected.

    Without `iter_count`, each receiving pool needs a local core consumer
    whose releases replenish the shared channel. DMA-drained receivers must
    specify `iter_count`; their initial tasks must fit in the hardware queue.

    This changes descriptor selection, not packet arrival order. A packet
    targeting a buffer whose lock is unavailable stalls the channel and all
    packets behind it, including packets for other FIFOs. The program must
    arrange its acquire/release order and buffering to avoid circular waits;
    matching average producer and consumer rates alone is not sufficient.
    Where several fifos share the channel, `--aie-objectfifo-verify` refuses
    one whose `iter_count` exceeds 1: its sender can get a whole pool ahead of
    the others. With `iter_count = 1`, a pool as deep as the rounds, no packet
    waits on a slot.

    `release_strategy` controls how the sending DMA receives work:

    * `cycle_buffers` uses a cyclic descriptor chain. Producer releases
      update buffer locks, and the DMA waits on those locks as it traverses
      the chain.
    * `push_queue` submits one DMA task per released object from the producer
      core. Device configuration does not submit an initial task. This lets
      multiple FIFOs share an MM2S channel without dedicating it to one
      FIFO's cyclic chain. Shared senders require packet transport with distinct
      packet IDs to route each FIFO's objects to its receivers.
      The lowering requires one descriptor per object
      and producer releases in a local core that supports queue instructions.
      Initialized objects are unsupported because no startup tasks send them.
      `aiex.dma_channel_reset_for` is unsupported for core-pushed channels;
      resetting one requires coordination with the issuing core and all
      senders sharing that channel.
      Repetitions use the task's repeat count; repeated out-of-order packets
      are unsupported because copies may need different destination
      out-of-order IDs (the receiving descriptors' hardware BD IDs).
      Without buffer synchronization, releases poll for queue space unless
      explicitly annotated with `assume_queue_space`.

    An omitted strategy defaults to `cycle_buffers`. When multiple FIFOs pin
    their producer ports to the same DMA channel on the same core tile,
    `--aie-objectfifo-split` selects `push_queue` for all of them. Shared shim
    channels continue to use runtime submission.

    `resident` names a module-level `memref.global` whose data an earlier
    configuration left in the device's buffer resident for it on the
    producer's tile. That buffer is the producer's one object, which starts
    full, as an initialized one does, and nothing writes: without a producer,
    the sending DMA sends it again whenever a receiver has room.

    ```
      memref.global "private" @weights : memref<256xi32>
      %w = aie.buffer(%mem) {resident = @weights} : memref<256xi32>
      aie.objectfifo @wts (%mem, { %core }, 1 : i32) {resident = @weights}
          : !aie.objectfifo<memref<256xi32>>
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$producerTile,
      Variadic<Index>:$consumerTiles, AIE_ObjectFifo_Depth:$elemNumber,
      TypeAttrOf<AIE_ObjectFifoType>:$elemType,
      // Optional consumer element type for asymmetric transfer granularity.
      // Producer sends elemType-sized transfers, consumer receives
      // consumerElemType-sized transfers. Either element size must be an
      // integer multiple of the other.
      OptionalAttr<TypeAttrOf<AIE_ObjectFifoType>>:$consumerElemType,
      BDDimLayoutArrayAttr:$dimensionsToStream,
      BDDimLayoutArrayArrayAttr:$dimensionsFromStreamPerConsumer,
      // Which hardware path carries the objects. Absent means auto: the
      // lowering uses shared memory when both ends reach one memory module and
      // nothing else about the fifo forces DMAs.
      OptionalAttr<ObjectFifoTransportAttr>:$transport,
      DefaultValuedAttr<BoolAttr, "false">:$plio,
      // disable_synchronization==true will skip lock generation for
      // objectfifo synchronous accesses
      DefaultValuedAttr<BoolAttr, "false">:$disable_synchronization,
      // repeat_count==1 means "do it once"
      OptionalAttr<ConfinedAttr<AIEI32Attr, [IntMinValue<1>]>>:$repeat_count,
      // What drives each end: a DMA channel (pinned or left to allocation) or
      // a core stream port. Absent means a DMA channel allocation picks;
      // cons_ports holds one entry per consumer.
      OptionalAttr<ObjectFifoEndPortAttr>:$prod_port,
      OptionalAttr<ObjectFifoEndPortArrayAttr>:$cons_ports,
      InitValuesArrayAttr:$initValues,
      OptionalAttr<BDPadLayoutArrayAttr>:$padDimensions,
      // Lowered onto the memtile MM2S channel; see aie.dma_start's pad_value.
      DefaultValuedOptionalAttr<AIEI32Attr, "0">:$padValue,
      OptionalAttr<AIEI32Attr>:$iter_count,
      OptionalAttr<ObjectFifoReleaseAttr>:$release_strategy,
      OptionalAttr<FlatSymbolRefAttr>:$resident);

  let assemblyFormat = [{
    $sym_name
    `(`
        custom<ObjectFifoProducerTile>($producerTile, $dimensionsToStream) `,`
        `{`
          custom<ObjectFifoConsumerTiles>($consumerTiles, $dimensionsFromStreamPerConsumer)
        `}`
        `,`
        $elemNumber
    `)` attr-dict `:` $elemType
    custom<ObjectFifoConsumerElemType>($consumerElemType)
    custom<ObjectFifoInitValues>(ref($elemNumber), ref($elemType), $initValues)
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Objects the producer's pool holds before anything fills it: its
    /// initial values, or its resident one.
    int initialObjects();

    int size(int index = 0) {
      if (llvm::isa<mlir::ArrayAttr>(getElemNumber()))
        return llvm::dyn_cast<mlir::IntegerAttr>(
                   llvm::dyn_cast<mlir::ArrayAttr>(getElemNumber())[index])
            .getInt();
      else
        return llvm::dyn_cast<mlir::IntegerAttr>(getElemNumber()).getInt();
    }

    TileOp getProducerTileOp();

    mlir::StringAttr name() {
      return getOperation()->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName());
    }

    AIE::BDDimLayoutArrayAttr getDimensionsFromStream(mlir::Value consumerTile);

    /// The path this fifo asks for. An absent `transport` attribute is auto.
    ObjectFifoTransportMode getTransportMode() {
      if (ObjectFifoTransportAttr t = getTransportAttr())
        return t.getMode();
      return ObjectFifoTransportMode::Auto;
    }

    bool forcesDMA() {
      return getTransportMode() == ObjectFifoTransportMode::DMA;
    }

    bool forcesSharedMemory() {
      return getTransportMode() == ObjectFifoTransportMode::SharedMem;
    }

    /// Whether the requested DMA transport selects receiving BDs by packet.
    bool getOutOfOrder() {
      if (ObjectFifoTransportAttr t = getTransportAttr())
        return t.getOutOfOrder();
      return false;
    }

    /// What drives consumer `index`'s end, or null for a DMA channel
    /// allocation picks.
    ObjectFifoEndPortAttr getConsumerPort(unsigned index) {
      if (mlir::ArrayAttr ports = getConsPortsAttr())
        return llvm::cast<ObjectFifoEndPortAttr>(ports[index]);
      return nullptr;
    }

    bool streamsFromProducer() {
      ObjectFifoEndPortAttr port = getProdPortAttr();
      return port && port.isCore();
    }

    bool streamsToConsumer(unsigned index) {
      ObjectFifoEndPortAttr port = getConsumerPort(index);
      return port && port.isCore();
    }

    /// Whether either end is wired to a core stream port.
    bool usesStream() {
      if (streamsFromProducer())
        return true;
      for (unsigned i = 0, e = getConsumerTiles().size(); i < e; ++i)
        if (streamsToConsumer(i))
          return true;
      return false;
    }

    /// The aie.objectfifo.link naming the fifo, if any.
    std::optional<ObjectFifoLinkOp> getLink();
    /// The aie.objectfifo.allocate naming the fifo, if any; its verifier
    /// refuses a second.
    std::optional<ObjectFifoAllocateOp> getAllocate();
    /// Whether a delegate on `delegate` holds objects both ends reach.
    static bool delegateReaches(const AIETargetModel &target, TileID delegate,
                                TileID producer, TileID consumer);
    /// Whether a fifo whose aie.objectfifo.allocate names a delegate on
    /// `delegate`, with its producer on `producer` and consumer on
    /// `consumer`, can keep its objects at that home: the delegate's memory,
    /// or for a fifo whose link sits on `linkTile`, the link's pool there.
    /// Both ends must reach the delegate and that home. False when the
    /// allocate is not honoured: the split then moves the fifo by DMA if
    /// allocateFallsBackToDMA(), and rejects it otherwise.
    static bool allocatedHome(const AIETargetModel &target, TileID producer,
                              TileID consumer, TileID delegate,
                              std::optional<TileID> linkTile);
    /// Whether the split moves the fifo by DMA, ignoring its
    /// aie.objectfifo.allocate, when allocatedHome finds no home: a link's
    /// participant that does not own the link's pool.
    bool allocateFallsBackToDMA();
    /// The consumer whose distribute, on the producer's tile, reads the
    /// fifo's objects in place, where the fifo has other consumers too and
    /// its aie.objectfifo.allocate names the producer's tile: the producer
    /// fills the distribute's pool, and each other consumer drains a
    /// whole-object segment of its own there, in place where it reaches the
    /// pool, else through one broadcast. Nothing otherwise.
    std::optional<unsigned> linkedInPlace();
    /// Whether consumer `consumer` drains in place a pool its readers share,
    /// where `positions` puts the tiles: a fifo of several consumers whose
    /// aie.objectfifo.allocate keeps its pool on the delegate, or filling its
    /// distribute's pool in place (linkedInPlace), serves each consumer whose
    /// core reaches the pool there, but the distribute; the rest drain it
    /// through one broadcast. False for any other fifo, nothing while a tile
    /// it needs is unplaced. By default, where the tiles are placed.
    std::optional<bool> drainsInPlace(unsigned consumer);
    std::optional<bool> drainsInPlace(unsigned consumer,
                                      TilePositions positions);
    /// Why the fifo's objects cannot be its link's pool's, should it share
    /// memory with the link; LinkPoolMisfit documents each reason.
    LinkPoolMisfit linkPoolMisfit();

    /// Why the fifo moves by DMA wherever its ends are placed; nothing when
    /// shared memory may carry it, which sharedMemoryOf then decides.
    std::optional<llvm::StringRef> dmaReason();
    /// The memory module a fifo dmaReason() leaves open shares with its
    /// producer on `producer`, its consumer on `consumer`, its
    /// aie.objectfifo.allocate's delegate, if any, on `delegate`, and its
    /// aie.objectfifo.link's tile, if any, on `linkTile`; None means DMA.
    static AIETargetModel::SharedMemory
    sharedMemoryOf(const AIETargetModel &target, TileID producer,
                   TileID consumer, std::optional<TileID> delegate,
                   std::optional<TileID> linkTile);
    /// Why the fifo moves by DMA where its ends are placed: dmaReason(), or
    /// that sharedMemoryOf() finds no module both reach; otherwise `shared`
    /// names the module. Nothing while an end it needs is unplaced.
    std::optional<llvm::StringRef>
    placedDmaReason(AIETargetModel::SharedMemory &shared);
    /// Why the producer's DMA end cannot push a task per object
    /// (`push_queue`): initialized objects, a producer that is not a core's
    /// sending DMA on a target with core-issued tasks, or no local producer
    /// release to submit them. Nothing when it can.
    std::optional<llvm::StringRef> pushQueueRefusal();
    /// Why a receiving DMA end, on a shim or not and out_of_order or not,
    /// cannot share its pinned channel with another fifo's: only a tile's
    /// out_of_order end, which takes each object into the buffer its header
    /// names, can. Nothing when it can.
    static std::optional<llvm::StringRef> sharedReceiveRefusal(bool shim,
                                                               bool outOfOrder);
    /// Whether another fifo moved by DMA pins the DMA channel this one's
    /// producer pins, on the same tile off a shim. A channel cycling on one
    /// fifo's buffers never reaches the other's, so aie-objectfifo-split
    /// gives both `push_queue`, a task pushed per object.
    bool sharesSendChannel();

    /// Objects in the pool an end keeps on its own tile when the fifo moves by
    /// DMA: the producer's when `consumer` is empty, else that consumer's. An
    /// end wired to a core stream port keeps none. A depth given per end is
    /// that end's pool; a 0 there, like a single depth, is spread: a core's end
    /// keeps what its largest acquire needs plus one, and an out-of-order
    /// fifo's at least its depth, a depth given per end included.
    int dmaDepth(std::optional<unsigned> consumer);
    /// Objects in the one pool of a fifo whose ends share a memory module; an
    /// end taking pieces (`fillParts`, `drainParts`) counts its own in the
    /// pool's whole objects.
    int sharedDepth();
    /// The producer's objects in each of the consumer's, where the consumer
    /// takes a whole number above one of them (`consumerElemType`), both
    /// plain rank-1 memrefs of one element type, the fifo repeating,
    /// reshaping and initializing nothing and having one consumer or its
    /// pool allocated on the producer's tile, and the producer's core taking
    /// one at a time: such a producer may fill each consumer object in
    /// place, a run at a time (`aie.objectfifo.core_endpoint`'s `parts`),
    /// for every consumer to read whole. 1 otherwise.
    int64_t fillParts();
    /// The consumer's objects in each of the producer's, the mirror of
    /// `fillParts`: such a consumer may drain each producer object in place,
    /// a run at a time. 1 otherwise.
    int64_t drainParts();
    /// The DMA end the fifo gets on its producer's tile (`consumer` empty) or
    /// consumer `consumer`'s, unless that end takes no BD ids of the tile's:
    /// a shim's, a stream port's, or a merge's or dispatch's but the one end
    /// its participants share. A link's pool is sized where `positions` puts
    /// the tiles (ObjectFifoLinkOp::getPoolDepth); by default, where they are
    /// placed.
    std::optional<PlannedDmaEnd> plannedDmaEnd(std::optional<unsigned> consumer);
    std::optional<PlannedDmaEnd> plannedDmaEnd(std::optional<unsigned> consumer,
                                               TilePositions positions);
    /// The link reading consumer `consumer`'s end, if any: each link on a tile
    /// takes the next of the fifo's consumer ends there, in order.
    ObjectFifoLinkOp getConsumerLink(unsigned consumer);
    /// The link on the producer's tile writing the fifo, if any.
    ObjectFifoLinkOp getProducerLink();
    /// Whether the two DMA ends the split gives the fifo, one circuit apart,
    /// may each take turns with other ends on one channel, as
    /// aie-objectfifo-allocate requires of both
    /// (ObjectFifoDmaEndpointOp::canTakeTurns), and the fifo shares its route
    /// with no other.
    bool canTakeTurns();

    /// The packet header this fifo asks its route to carry, or null for a
    /// circuit-switched connection.
    PacketInfoAttr packetHeader() {
      if (ObjectFifoTransportAttr t = getTransportAttr())
        return t.getPacket();
      return nullptr;
    }

    /// Returns the consumer element type if set, otherwise the producer type.
    mlir::Type getConsumerElemTypeOrDefault() {
      if (auto ct = getConsumerElemType())
        return ct.value();
      return getElemType();
    }
  }];

  let builders = [OpBuilder<
      (ins "mlir::StringAttr":$sym_name, "mlir::Value":$producerTile,
          "mlir::ValueRange":$consumerTiles, "mlir::Attribute":$elemNumber,
          "mlir::Type":$elem_type,
          CArg<"llvm::ArrayRef<AIE::BDDimLayoutAttr>",
               "{}">:$dimensionsToStream,
          CArg<"llvm::ArrayRef<AIE::BDDimLayoutArrayAttr>",
               "{}">:$dimensionsFromStreamPerConsumer,
          CArg<"llvm::ArrayRef<AIE::BDPadLayoutArrayAttr>",
               "{}">:$padDimensions),
      [{
      odsState.addOperands(producerTile);
      odsState.addOperands(consumerTiles);
      odsState.addAttribute(getSymNameAttrName(odsState.name), sym_name);
      odsState.addAttribute(getElemNumberAttrName(odsState.name), elemNumber);
      odsState.addAttribute(getElemTypeAttrName(odsState.name), mlir::TypeAttr::get(elem_type));
      odsState.addAttribute(getDimensionsToStreamAttrName(odsState.name),
                            odsBuilder.getAttr<BDDimLayoutArrayAttr>(dimensionsToStream));
      odsState.addAttribute(getDimensionsFromStreamPerConsumerAttrName(odsState.name),
                            odsBuilder.getAttr<BDDimLayoutArrayArrayAttr>(dimensionsFromStreamPerConsumer));
    }]>];
}

def AIE_ObjectFifoAllocateOp
    : AIE_Op<"objectfifo.allocate", [HasParent<"DeviceOp">]> {
  let summary = "Sets a tile's memory module as the target for an objectfifo's "
                "memory allocation";
  let description = [{
    Specify a tile's memory module to be used as the allocation target for this objectfifo.
    Only works if all the objectfifo's tiles, producer and consumers, have shared memory access to
    the specified tile's memory module.

    In the following example the objects of @of4 will be allocated on %tile14:
    ```
      aie.objectfifo @of4 (%tile13, { %tile14 }, 2 : i32) : !aie.objectfifo<memref<256xi32>>
      aie.objectfifo.allocate @of4 (%tile14)
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$objFifo_name, Index:$delegateTile);

  let hasCustomAssemblyFormat = 1;

  let assemblyFormat = [{
    $objFifo_name `(` $delegateTile `)` attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ObjectFifoCreateOp getObjectFifo();
    TileOp getDelegateTileOp();
  }];
}

def AIE_ObjectFifoLinkOp : AIE_Op<"objectfifo.link", [HasParent<"DeviceOp">]> {
  let summary = "Links two objectFifos through an intermediary tile's DMA";
  let description = [{
    The `aie.objectfifo.link` operation marks two or more `objectFifos` as linked. This implies that the `objectFifos` form
    one dataflow movement which is split accross multiple `objectFifos`. Specifically, during the `objectFifo` lowering there will
    be less memory elements generated at the link point (i.e., the shared tile of all `objectFifos` in the link) as the `objectFifos` can share.

    The `objectFifos` which are linked must have a link point (i.e., a shared AIE tile).

    Example:
    ```
      aie.objectfifo @of1 (%t70, { %t72 }, 2) : !aie.objectfifo<memref<64xi16>>
      aie.objectfifo @of2 (%t72, { %t74 }, 2) : !aie.objectfifo<memref<64xi16>>
      aie.objectfifo.link [@of1] -> [@of2] ([] [])
    ```
    This operation links two `objectFifos` which have tile `%t72` as a link point. The offset input arrays are not required as the full size of
    the objects are transferred from @of1 to @of2.

    To achieve a broadcast pattern through the link tile, the output `objectFifo` should have a list of all the consumers tiles.
    To achieve a distribute pattern from the link tile, there should be multiple output `objectFifos` in the OjbectFifoLinkOp. In this case,
    parts will be taken out of the input `objectFifo`'s buffers based on dst_offsets input array.
    The join pattern is the exact inverse of the distribute one and uses the src_offsets input array instead.

    In the cases of the join and distribute patterns, the link has some special restrictions on `toStream` and `fromStream` dimensions:
    - join: the `toStream` dimensions of the output `objectFifo` cannot access an index beyond the length of the minimum transfer length in the src_offsets.
    - distribute: the `fromStream` dimensions of the input `objectFifo` cannot access an index beyond the length of the minimum transfer length in dst_offsets.

    Join and distribute hand each participant its own slice of the shared object, so the link point must have a memory module
    to hold that object and the device must have counting locks to guard the slices independently.

    A 1:1 link's output may walk the whole stream of input objects rather than one object, for example to cut overlapping
    windows of rows. Its `toStream` dimensions then reach past one input object, the outer dimension enumerates the outputs
    and steps whole input objects, and the inner dimensions are one output's transfer, as many elements as the output object.
    At most one inner dimension steps by exactly one input object (the rows of a window); the others stay inside an object.
    `padDimensions` may pad only the outer dimension, where `(before, after)` counts zero objects ahead of and behind the
    stream, so walk coordinates start at the first of them. The link infers how many objects the stream holds:
    `(outputs - 1) * advance + span - before - after`.
    ```
      aie.objectfifo @rows (%shim, { %mem }, 2) : !aie.objectfifo<memref<8xi32>>
      aie.objectfifo @windows (%mem dimensionsToStream [<size = 4, stride = 8>, <size = 3, stride = 8>,
                                                        <size = 8, stride = 1>], { %core }, 2)
        {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 1, const_pad_after = 1>,
                                                  <const_pad_before = 0, const_pad_after = 0>,
                                                  <const_pad_before = 0, const_pad_after = 0>]>}
        : !aie.objectfifo<memref<24xi32>>
      aie.objectfifo.link [@rows] -> [@windows] ([] [])
    ```
    Here four rows of 8 become four windows of three rows each, a zero row above the first and below the last. The MemTile
    link point holds all the stream's objects at once in one buffer (the fifos' depths do not apply), counted on one lock
    pair, so the stream has at most as many objects as a lock counts, and each output is one descriptor on the MemTile
    channel.

    `mode = #aie.link_mode<time>` shares the objects in time instead: the participants take turns with whole objects. Several
    inputs are a merge, one fan-in route into the link point's one filling channel, whose objects arrive in whatever order the
    producers send them. Several outputs are a dispatch, the link point's one draining channel handing object k to output
    k mod n. The turns are told apart by packet headers, so the shared side is packet-switched. Every participant carries
    the same object type and offsets are not given.

    ```
      aie.objectfifo.link [@from_a, @from_b] -> [@x] ([] []) {mode = #aie.link_mode<time>}
      aie.objectfifo.link [@y] -> [@to_a, @to_b] ([] []) {mode = #aie.link_mode<time>}
    ```
  }];

  let arguments = (ins SymbolRefArrayAttr:$fifoIns,
      SymbolRefArrayAttr:$fifoOuts, I64ArrayAttr:$src_offsets,
      I64ArrayAttr:$dst_offsets,
      DefaultValuedAttr<ObjectFifoLinkModeAttr,
                        "::xilinx::AIE::ObjectFifoLinkMode::Space">:$mode);

  let hasCustomAssemblyFormat = 1;

  let assemblyFormat = [{
    $fifoIns `->` $fifoOuts `(` $src_offsets $dst_offsets `)` attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    std::vector<ObjectFifoCreateOp> getInputObjectFifos();
    std::vector<ObjectFifoCreateOp> getOutputObjectFifos();
    /// The consumer end of input `in` this link reads on its tile, if any
    /// (ObjectFifoCreateOp::getConsumerLink's inverse).
    std::optional<unsigned> getInputEnd(ObjectFifoCreateOp in);
    bool isTime() { return getMode() == ObjectFifoLinkMode::Time; }
    bool isJoin() { return !isTime() && getFifoIns().size() > 1; }
    bool isDistribute() { return !isTime() && getFifoOuts().size() > 1; }
    /// Several inputs taking turns into one channel.
    bool isMerge() { return isTime() && getFifoIns().size() > 1; }
    /// One channel taking turns between several outputs.
    bool isDispatch() { return isTime() && getFifoOuts().size() > 1; }
    std::optional<mlir::Value> getOptionalSharedTile();
    // The fifo whose object type on the shared tile sizes the pool.
    ObjectFifoCreateOp getPoolOwner();
    // `fifo`'s object type on the shared tile: an input's as its consumer
    // receives it (`consumerElemType`), an output's as its producer sends it.
    AIEObjectFifoType getLinkedElemType(ObjectFifoCreateOp fifo);
    // The pool's (offset, size) segments in the owner's elements: one per
    // participant on a join's or distribute's many side, else the whole
    // object.
    llvm::SmallVector<std::pair<int64_t, int64_t>> getPoolSegments();
    // How many of join input `in`'s objects its pool segment takes a round,
    // one receiving descriptor each: more than one only for an out-of-order
    // input of rank-1 objects with no walk or repeat, whose segment holds a
    // whole number of them, joined into an object drained with no walk,
    // padding or repeat, on a target with semaphore locks.
    int64_t getJoinPieces(ObjectFifoCreateOp in);
    std::optional<int> getRepeatCount();
    std::vector<int> getJoinTransferLengths();
    std::vector<int> getDistributeTransferLengths();
    // Whether the output walks the whole stream of input objects (a window),
    // not one object: a 1:1 link whose output's dimensions walk `outputs`
    // objects of the output's size, the outer dimension stepping outputs.
    bool walksStream();
    // The window a stream walk reads, in input objects.
    mlir::LogicalResult getStreamWindow(StreamWindow &window);
    // When the pool owner is an input, the consumer of it whose end the pool
    // is: one on the shared tile, after those earlier links took there.
    std::optional<unsigned> getOwnerConsumerIndex();
    // What sizes the link's pool regardless of placement; depthAt applies a
    // placement.
    LinkPoolPlan getPoolPlan();
    int64_t getPoolDepth();
    int64_t getPoolDepth(TilePositions positions);
  }];
}

def AIE_ObjectFifoSegmentOp
    : AIE_Op<"objectfifo.segment", [HasParent<"ObjectFifoPoolOp">, AIESymbol]> {
  let summary =
      "A slice of every buffer in an aie.objectfifo.pool, and its locks";
  let description = [{
    Segments partition the object an `aie.objectfifo.pool` holds. Every buffer
    in the pool carries every segment, so a segment names the same run of
    elements in each of them.

    An endpoint names the segments it fills or drains, which is how one pool
    serves several independent actors: each holds its own slice under its own
    locks.

    `produceLock` and `consumeLock` are filled in by
    `--aie-objectfifo-allocate`, which leaves alone whatever is already named.
    A segment naming another in `locksOf` counts on that segment's pair, a
    counting semaphore: each of them takes one count of it per object, so a
    reader of all of them acquires as many. `--aie-objectfifo-split` makes
    such runs for a join source that gives several of its objects a round
    (one segment each), so the join tile holds one pair per source.

    `manualFill` and `manualDrain` hand one end of the segment to a DMA
    program the author writes, such as an `aie.mem` whose buffer descriptors
    name this segment's locks. `--aie-objectfifo-verify` then asks for no
    endpoint at that end, since the pool ops do not describe who works it.
    The author owes the lock protocol the other end expects: a filler acquires
    `produceLock` and releases `consumeLock`, a drainer the reverse, by the
    same count per object. Setting the attribute also claims that end, so a
    segment carrying it must not also name an endpoint there.

    Example:
    ```
      aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, AIEI32Attr:$offset,
      AIEI32Attr:$size, OptionalAttr<FlatSymbolRefAttr>:$produceLock,
      OptionalAttr<FlatSymbolRefAttr>:$consumeLock, UnitAttr:$manualFill,
      UnitAttr:$manualDrain, OptionalAttr<FlatSymbolRefAttr>:$locksOf);

  let assemblyFormat = [{
    $sym_name attr-dict
  }];
}

def AIE_ObjectFifoPoolOp
    : AIE_Op<"objectfifo.pool", [HasParent<"DeviceOp">, AIESymbol, SymbolTable,
                                 SingleBlock, NoTerminator]> {
  let summary = "A rotating set of buffers and the locks guarding them";
  let description = [{
    A set of buffers and the locks that guard how they are accessed.

    A pool holds `depth` buffers of `elemType` on one tile. The buffers are
    used in rotation, and each one is what an objectFifo calls an object, so
    `depth` is the fifo's object count.

    The body holds one `aie.objectfifo.segment` per way the object is divided,
    in increasing offset order, together covering it exactly. An ordinary pool
    has one segment spanning the whole object; a pool that several endpoints
    fill or drain independently has one per participant. A pool several
    readers drain whole, each at its own pace, instead has one whole-object
    segment per reader, all of which its filler fills.

    On AIE1 a buffer is guarded by a single binary lock that rotates with it,
    with no way to guard part of a buffer; such a pool carries `locks`, one
    per buffer, and cannot be divided into more than one segment.

    `buffers` and `locks` are filled in by `--aie-objectfifo-allocate`, which
    leaves alone whatever is already named.

    Example:
    ```
      aie.objectfifo.pool @pool(%tile) {
        depth = 2 : i32,
        buffers = [@buff_0, @buff_1]
      } : memref<16xi32> {
        aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32,
                                    produceLock = @prod, consumeLock = @cons}
      }
    ```

  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$tile, AIEI32Attr:$depth,
      TypeAttrOf<AnyMemRef>:$elemType,
      OptionalAttr<FlatSymbolRefArrayAttr>:$buffers,
      OptionalAttr<FlatSymbolRefArrayAttr>:$locks,
      // Senders replicate each object `repeatCount` times before moving on to
      // the next one. Receivers take and give back that many lock units at
      // once, and the lock initializers scale with it.
      OptionalAttr<AIEI32Attr>:$repeatCount,
      // No locks are created for this pool; its actors are unsynchronized.
      DefaultValuedAttr<BoolAttr, "false">:$disableSynchronization,
      // If lowered from a high-level ObjectFifo, the name of that fifo.
      // Used to group ops lowered by the same ObjectFifo.
      OptionalAttr<StrAttr>:$fifoName, InitValuesArrayAttr:$initValues,
      // The objects sit side by side in one buffer, which `buffers` names,
      // so one descriptor can read across several of them.
      UnitAttr:$contiguous,
      // On a contiguous pool, `[before, after]` objects of zeros around the
      // `depth` objects in its buffer, which no endpoint fills.
      OptionalAttr<DenseI32ArrayAttr>:$zeroObjects,
      // The memref.global whose resident data `buffers` already hold, so the
      // pool starts full without initial values.
      OptionalAttr<FlatSymbolRefAttr>:$resident);

  let regions = (region SizedRegion<1>:$segments);

  let assemblyFormat = [{
    $sym_name `(` $tile `)` attr-dict `:` $elemType $segments
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The tile op backing this op's tile operand; placed or logical.
    TileLike getTileLike();

    /// Byte-agnostic element count of one object, taken from the element type.
    int64_t getObjectSize();
    /// Whether it leads with whole-object segments, a reader each: several
    /// alone, or before pieces tiling the object (a distribute its input's
    /// producer fills in place, ObjectFifoCreateOp::linkedInPlace).
    bool hasReaderSegments();

    /// Size of one object in bytes, under the closest data layout.
    int64_t getObjectSizeInBytes();

    /// Objects each buffer holds: one, or on a contiguous pool `depth` and
    /// its zero objects.
    int64_t getObjectsPerBuffer();

    /// Objects the pool holds before any endpoint fills it: its initial
    /// values, or all of them when its buffers hold resident data.
    int initialObjects();

    /// One entry per way the object is divided, in increasing offset order.
    std::vector<ObjectFifoSegmentOp> getSegmentOps();

    /// The objects themselves, empty until --aie-objectfifo-allocate has run.
    /// Buffers registered against a shim end are aie.external_buffer.
    llvm::SmallVector<BufferLike> getBufferOps();

    /// Every lock the pool holds, whichever form the device uses.
    llvm::SmallVector<LockOp> getLockOps();

    /// The pool's name without the end marker, which buffers and locks are
    /// named after.
    llvm::StringRef getBaseName();

    /// Whether one BD per side can walk the pool whole.
    bool canWalkWhole();
  }];
}

def AIE_ObjectFifoCoreEndpointOp
    : AIE_Op<"objectfifo.core_endpoint", [HasParent<"DeviceOp">, AIESymbol]> {
  let summary = "What a core needs to fill or drain the next object in a pool";
  let description = [{
    Names the pool a core works through, whether it fills or drains it, and which
    of the pool's segments it handles. Omitting `segments` selects the pool's
    only segment and is invalid for a multi-segment pool.

    A core's `aie.objectfifo.acquire` and `aie.objectfifo.release` refer to this op.
    Releases at different locations in the core share the endpoint's rotating
    object index.

    Only endpoints that submit core-pushed DMA tasks carry `core_push`.
    DMA lowering generates it for `push_queue` senders; see `#aie.core_push`
    for its queue and descriptor mapping. Cyclic DMA senders and core
    consumers do not use it.

    An endpoint covering only part of an object hands the core a
    `memref.subview` of the run its segments span, so a core can take one side
    of a join or distribute.

    A filling endpoint with `parts` fills each object of its run in that many
    equal pieces, one of its own objects at a time and in order: the producer
    of an asymmetric fifo whose consumer takes `parts` of its objects at once
    (`consumerElemType`), its two ends sharing the pool in place. Its acquire
    of an object's first piece takes the object's produce lock (a piece it
    holds already takes nothing), and its release of the last piece releases
    its consume lock, so the locks count whole objects however many pieces
    fill one; the core reaches each piece through a `memref.view` at its byte
    offset. With `core_push`, the release of an object's last piece pushes its
    descriptors, as a whole object's release does. A draining endpoint with
    `parts` is the mirror: the consumer of an
    asymmetric fifo taking a `parts`th of the producer's objects at once reads
    each object in pieces, its first piece's acquire taking the consume lock
    and its last piece's release releasing the produce lock.

    Example:
    ```
      aie.objectfifo.core_endpoint @reader(%tile) drains @pool
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$tile,
      ObjectFifoRole:$role, FlatSymbolRefAttr:$pool,
      OptionalAttr<FlatSymbolRefArrayAttr>:$segments,
      OptionalAttr<ObjectFifoCorePushAttr>:$core_push,
      OptionalAttr<I64Attr>:$parts);

  let assemblyFormat = [{
    $sym_name `(` $tile `)` $role $pool attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The tile op backing this op's tile operand; placed or logical.
    TileLike getTileLike();
    ObjectFifoPoolOp getPoolOp();
    bool drains() { return getRole() == ObjectFifoRole::Drain; }

    /// Segments this endpoint is responsible for.
    std::vector<ObjectFifoSegmentOp> getSelectedSegments();

    /// The run of elements this endpoint's segments span, as an offset into
    /// the pool's object and a length.
    std::pair<int64_t, int64_t> getExtent();

    /// The memref a core acquires through this endpoint: the pool's own type
    /// where it covers the whole object, and a view into it otherwise; with
    /// `parts`, one piece of the run.
    mlir::MemRefType getAccessType();

    /// The pieces each object of its run is filled in (`parts`), 1 by default.
    int64_t getNumParts() { return getParts().value_or(1); }
  }];
}

def AIE_ObjectFifoDmaEndpointOp
    : AIE_Op<"objectfifo.dma_endpoint", [HasParent<"DeviceOp">, AIESymbol,
                                         DeclareOpInterfaceMethods<
                                             RouteEndpoint>]> {
  let summary =
      "What a DMA channel needs to fill or drain the next object in a pool";
  let description = [{
    Names the pool a DMA channel works through, whether it fills or drains it,
    which of the pool's segments it handles, and the channel itself. Omitting
    `segments` selects the pool's only segment and is invalid for a
    multi-segment pool.

    `dimensions` and `padDimensions` are positional: entry N describes the
    segment named by `segments[N]`. When present, either attribute must have
    exactly as many entries as `segments`; an empty inner array means no
    transformation or padding for that segment.

    `--aie-objectfifo-lower-dmas` turns this into the buffer descriptor chain
    that walks the pool's buffers, and consumes it.

    `channelIndex` is the DMA channel this endpoint drives; the direction
    follows its role. Leaving it out lets `--aie-objectfifo-allocate` pick one,
    and writing it down pins it.

    A draining endpoint with `dispatch` takes turns between destinations: its
    k-th object goes to `dispatch[k mod n]`. Each listed destination is reached
    by one packet-switched `aie.route` from this endpoint, and every object
    carries that route's header, so one channel feeds several consumers in a
    fixed order. `--aie-objectfifo-allocate` records the headers in
    `dispatchPackets`, one per entry of `dispatch`.

    Endpoints with `turns` share one channel: its k-th object belongs to the
    endpoint `turns[k mod n]`, and each endpoint keeps its own pool and locks.
    Every endpoint named lists the same `turns`, on one tile, one way. The
    order tells their objects apart, so a circuit route carries them, and the
    endpoints at its other end take the same turns.
    `--aie-objectfifo-allocate` shares channels this way when a tile has too
    few, in the order the core working through the pools needs their objects.

    Example:
    ```
      aie.objectfifo.dma_endpoint @out(%tile) drains @pool {channelIndex = 0}
      aie.objectfifo.dma_endpoint @hub(%mem) drains @y {dispatch = [@a_in, @b_in]}
      aie.route from @hub to [@a_in] {packet = #aie.packet_info<>}
      aie.route from @hub to [@b_in] {packet = #aie.packet_info<>}
      aie.objectfifo.dma_endpoint @a_in(%core) fills @a {turns = [@a_in, @a_in, @b_in]}
      aie.objectfifo.dma_endpoint @b_in(%core) fills @b {turns = [@a_in, @a_in, @b_in]}
    ```

    `out_of_order` has direction-specific behavior. A filling endpoint
    receives over S2MM and enables packet-directed BD selection. A draining
    endpoint sends over MM2S and places the matching receiving BD ID in each
    packet header. `out_of_order_tags` is a compiler-generated array of BD
    tags, indexed by buffer slot: on a filling endpoint, the tag each
    receiving descriptor takes as its `bd_tag`, which BD ID assignment later
    resolves to a hardware ID; on a draining endpoint, its destination's,
    which each packet header names. A filling endpoint's tags are its own, so
    endpoints filling disjoint segments of one pool (a join) share a channel,
    each packet naming the segment of the buffer it lands in. Broadcast
    destinations share their tags; a relay's incoming and outgoing transfers
    have separate mappings, so relaying an object can select a different BD ID
    on the next hop.

    On a draining (MM2S) endpoint, `release_strategy` selects cyclic DMA
    execution or core-issued tasks, as described for `aie.objectfifo`.
    `push_queue` lowering creates one unchained descriptor per object and
    records its tag and channel on the filling core endpoint. A pool
    supports only one such draining endpoint, including when endpoints select
    disjoint segments.
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, Index:$tile,
      ObjectFifoRole:$role, FlatSymbolRefAttr:$pool,
      OptionalAttr<FlatSymbolRefArrayAttr>:$segments,
      OptionalAttr<AIEI32Attr>:$channelIndex,
      OptionalAttr<BDDimLayoutArrayArrayAttr>:$dimensions,
      OptionalAttr<BDPadLayoutArrayArrayAttr>:$padDimensions,
      DefaultValuedOptionalAttr<AIEI32Attr, "0">:$padValue,
      // For bounded execution: this endpoint stops after cycling through all
      // buffers this many times, and runs forever when absent. A sender
      // replicating each object `repeat_count` times covers the same objects
      // in that many fewer cycles than the receiver opposite it.
      OptionalAttr<AIEI32Attr>:$iterCount, OptionalAttr<PacketInfoAttr>:$packet,
      // ObjectFifo name used by runtime records.
      OptionalAttr<StrAttr>:$fifoName,
      OptionalAttr<FlatSymbolRefArrayAttr>:$dispatch,
      OptionalAttr<PacketInfoArrayAttr>:$dispatchPackets,
      OptionalAttr<FlatSymbolRefArrayAttr>:$turns,
      // On a filling (S2MM) endpoint, enable out-of-order reception. On a
      // draining (MM2S) endpoint, set the receiving BD ID in each packet's
      // header. See aie.objectfifo's transport attribute.
      UnitAttr:$out_of_order,
      OptionalAttr<DenseI32ArrayAttr>:$out_of_order_tags,
      // Sending strategy for a draining (MM2S) endpoint. Filling endpoints do
      // not use this setting. See aie.objectfifo's release_strategy.
      OptionalAttr<ObjectFifoReleaseAttr>:$release_strategy);

  let assemblyFormat = [{
    $sym_name `(` $tile `)` $role $pool attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The tile op backing this op's tile operand; placed or logical.
    TileLike getTileLike();
    ObjectFifoPoolOp getPoolOp();
    bool drains() { return getRole() == ObjectFifoRole::Drain; }

    /// Segments this endpoint is responsible for.
    std::vector<ObjectFifoSegmentOp> getSelectedSegments();

    /// Descriptors in one pass over the pool: per object, each selected
    /// segment's chain (`getSegmentChain`); on a contiguous pool, one per
    /// output of a draining walk over the stream, and otherwise one stepping
    /// through the objects, or one per turn of the unrolled chain of turns,
    /// each stepping over the others' objects.
    int64_t getNumDescriptors();
    /// The descriptors that move selected segment `position`, a chain where
    /// one descriptor on this tile cannot and `getUnchainedReason` gives no
    /// reason it must: a walk deeper than the tile's descriptor, one per
    /// index of its outer dimensions; a linear segment past one descriptor's
    /// length, in equal pieces. The first takes the object's lock and the
    /// last gives it back.
    llvm::SmallVector<SegmentPiece> getSegmentChain(size_t position);
    /// Why this end moves selected segment `position` in one descriptor
    /// whatever its length or walk, if it does.
    std::optional<llvm::StringRef> getUnchainedReason(size_t position);
    /// Whether this end drains a contiguous pool by a walk over its stream.
    bool walksStream();
    /// The window a stream walk reads, in the pool's objects.
    mlir::LogicalResult getStreamWindow(StreamWindow &window);
    /// Times the chain runs per pass: the pool's repeat count at the draining
    /// end, once at the filling end.
    int64_t getRepeat();
    /// Whether the channel's own repeat count replays the chain, which it can
    /// only for a single descriptor, rather than copies of it.
    bool repeatsInHardware();
    /// Passes over the pool before a dispatching endpoint's turns line up
    /// with its objects again: lcm(depth, turns) / depth, and 1 otherwise.
    int64_t getDispatchPasses();
    /// Buffer descriptors `--aie-objectfifo-lower-dmas` emits for this
    /// endpoint: the pass's descriptors, copied per repeat unless the
    /// repeat runs in hardware, for every dispatch pass. The one chain of
    /// endpoints taking turns is counted at the first one `turns` names.
    int64_t getNumBDs();
    /// Whether an end may take turns with other ends on one channel: not one
    /// that pushes a queue task per object, is pinned to a channel,
    /// dispatches, carries packets, iterates a bounded count, repeats or
    /// walks a stream window.
    static bool canTakeTurns(bool pushQueue, bool pinned, bool dispatch,
                             bool packet, bool iterates, int64_t repeat,
                             bool walksStream);
    /// The same, and not one moving an object as a chain of descriptors.
    bool canTakeTurns();
  }];
}

def AIE_ObjectFifoRegisterExternalBuffersOp
    : AIE_Op<"objectfifo.register_external_buffers", [HasParent<"DeviceOp">,
                                                      TileElement,
                                                      IsShimNOCTile]> {
  let summary = "Registers external buffers to an objectFifo's shim tile(s) "
                "for use in the associated shim DMA(s)";
  let description = [{
    The `aie.objectfifo.register_external_buffers` operation is used to register one or multiple external buffers
    to the shim tile(s) used in an `objectFifo` creation. During the `objectFifo` lowering pass, shim DMAs that are
    generated for those shim tiles will use the registered external buffers. This is currently done because
    external buffers typically have a different size than the AIE buffers which are used in the AIE tiles of the
    same `objectFifos`.

    Example:
    ```
      aie.objectfifo @of1 (%t70, %t73, 2) : !aie.objectfifo<memref<64xi16>>
      %buffer_in_0  = aie.external_buffer : memref<512 x i16>
      %buffer_in_1  = aie.external_buffer : memref<512 x i16>
      aie.objectfifo.register_external_buffers @of1 (%t70, {buffer_in_0, buffer_in_1}) : (memref<512 x i16>, memref<512 x i16>)
    ```
    This operation registers external buffers `%buffer_in_0` and `%buffer_in_1` to use in the shim_dma of shimTile `%t70`.
  }];

  let arguments = (ins FlatSymbolRefAttr:$objFifo_name, Index:$tile,
      Variadic<AnyMemRef>:$externalBuffers);

  let assemblyFormat = [{
    attr-dict $objFifo_name `(` $tile `,` `{` $externalBuffers `}` `)` `:` `(` type($externalBuffers) `)`
  }];

  let extraClassDeclaration = [{
    TileOp getTileOp();
    ObjectFifoCreateOp getObjectFifo();
  }];
}

def AIE_ObjectFifoAcquireOp : AIE_Op<"objectfifo.acquire", []> {
  let summary = "Acquire operation to lock and return objects of an ObjectFifo";
  let description = [{
    The `aie.objectFifo.acquire` operation acquires the locks of the next objects
    in the `objectFifo` and returns one memref per object. The mode it acquires
    the locks in is chosen based on the port (producer: acquire for write,
    consumer: acquire for read).

    This operation is then converted by the `--aie-objectfifo-lower-cores` into `aie.use_lock` operations on
    the locks of the `objectFifo` objects that will be acquired. The acquire names every object the process
    wants to hold, so only the ones it does not hold already are taken. For example, if two objects have been
    acquired in the past and none have yet to be released by the same process, then performing another acquire
    operation on the same `objectFifo` within the same process of size two or less will not result in any new
    use_lock operations (and for size greater than two, only (size - 2) use_lock operations will be performed).

    Example:
    ```
      %a, %b = aie.objectfifo.acquire @of1 (Consume, 2) : memref<16xi32>, memref<16xi32>
    ```
    This operation acquires the locks of the next two objects in the `objectFifo` named `@of1` from its consumer
    port and returns them.

    The port is omitted when the target is an endpoint, whose role already fixes the direction:
    ```
      %a = aie.objectfifo.acquire @of1_prod (1) : memref<16xi32>
    ```
  }];

  let arguments = (ins OptionalAttr<ObjectFifoPort>:$port,
      FlatSymbolRefAttr:$objFifo_name);

  let results = (outs Variadic<AnyMemRef>:$objects);

  let assemblyFormat = [{
    attr-dict $objFifo_name `` custom<ObjectFifoAcquireObjects>($port, type($objects))
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ObjectFifoCreateOp getObjectFifo();
    int acqNumber() { return getObjects().size(); }
  }];
}

def AIE_ObjectFifoReleaseOp : AIE_Op<"objectfifo.release", []> {
  let summary = "Release operation for object locks in an ObjectFifo";
  let description = [{
    The `aie.objectFifo.release` operation releases the locks of the given number of objects
    in the `objectFifo`. The mode it releases the locks in is chosen based on the `port`
    (producer: release for read, consumer: release for write).

    This operation is then converted by the `--aie-objectfifo-lower-cores` into `aie.use_lock` operations.

    Example:
    ```
      aie.objectfifo.release @of1 (Produce, 1)
    ```
    This operation releases the lock of the next object in the `objectFifo` named `@of1` from producer port.

    `assume_queue_space` tells the compiler to omit queue-space polling for
    DMA pushes generated by this release. It applies both to producer releases
    that submit `push_queue` send tasks and to consumer releases that replenish
    an out-of-order receive queue. Buffer synchronization and task submission
    are unchanged, and other release operations are unaffected.

    The attribute is a programmer assertion: every push generated by this
    release must have a free queue slot whenever it executes. Releasing several
    objects may generate several pushes, each of which needs space. An
    incorrect assertion can cause hardware to discard a task and stall the
    program. Without the attribute, the compiler's usual queue analysis and
    polling rules apply.

    ```
      aie.objectfifo.release {assume_queue_space} @of1 (Produce, 1)
    ```

    The port is omitted when the target is an endpoint, whose role already fixes the direction:
    ```
      aie.objectfifo.release @of1_prod (1)
    ```
  }];

  let arguments = (ins OptionalAttr<ObjectFifoPort>:$port,
      FlatSymbolRefAttr:$objFifo_name,
      ConfinedAttr<AIEI32Attr, [IntMinValue<1>]>:$size,
      UnitAttr:$assume_queue_space);

  let assemblyFormat = [{
    attr-dict $objFifo_name `` custom<ObjectFifoReleaseCount>($port, $size)
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ObjectFifoCreateOp getObjectFifo();
    int relNumber() { return getSize(); }
  }];
}

def AIE_BDChainOp
    : AIE_Op<"bd_chain", [AIESymbol, SkipAccessibilityCheckTrait]> {
  let summary = "Definition of a Parametrizable Chain of Buffer Descriptors";
  let description = [{
    This operation allows you to define buffer descriptor chains with parametrizable inputs.
    This is useful for common patterns such as double buffering (ping-pong) that may look identical but use different input/output buffers and locks.
    Currently, only buffers and locks are parametrizable.

    Once defined, an abstract BD chain can be used elsewhere using AIEX ops in the runtime sequence.
    In the future, abstract BD chains will also be usable elsewhere, inside the static configuration.
    At its usage sites, the abstract BD chain will be concretized with the given input arguments.
  }];

  let arguments = (ins SymbolNameAttr:$sym_name);
  let regions = (region AnyRegion:$body);

  let extraClassDeclaration = [{
  }];
  let hasCustomAssemblyFormat = 1;
}

def AIE_RuntimeSequenceOp : AIE_Op<"runtime_sequence", [AIESymbol, NoTerminator,
                                                        HasParent<"DeviceOp">,
]> {
  let summary = "Program the configuration co-processor of the AI Engine array";
  let description = [{
    Instructions in this operation allow for runtime (re-)configuration of the AI Engine array, such as configuring data movement buffer descriptors.
    These instructions will execute on the configuration co-processor of the AI Engine array.

    Typically, these instructions include configuring the data transfers between host and AIE array on the shims.
    The input arguments are arguments passed in from the host at kernel invocation time. This may include buffers on the host.
  }];
  let arguments = (ins DefaultValuedAttr<
                       SymbolNameAttr,
                       "getDefaultRuntimeSequenceName()">:$sym_name,
      // Should the `--aie-lower-scratchpad-parameters` pass prepend code to
      // this runtime sequence copying and synchronizing scratchpad parameters?
      // Defaults to true if the scratchpad parameter feature is used anywhere
      // (`aiex.read_scratchpad_parameter` on cores, `offset_parameter` on BDs).
      // Set to false once emitted, so it does not get re-emitted.
      OptionalAttr<BoolAttr>:$emit_parameter_sync_preamble,
      // Which of the runtime sequence arguments is the trace buffer, if any?
      OptionalAttr<TraceBufferAttr>:$trace_buffer,
      // If this runtime sequence produces multiple traces, `trace_slices`
      // states which slice of the trace buffer corresponds to which trace.
      OptionalAttr<TraceSliceArrayAttr>:$trace_slices,
      // Set by `--aie-lower-scratchpad-parameters` on a sequence no `aiex.run`
      // calls, a command of its own with its own scratchpad: the parameters
      // its run reads, whose state-table slots are distinct.
      OptionalAttr<FlatSymbolRefArrayAttr>:$scratchpad_parameters);
  let regions = (region AnyRegion:$body);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    static llvm::StringRef getDefaultRuntimeSequenceName() { return "sequence"; }
    static RuntimeSequenceOp getForSymbolInDevice(DeviceOp deviceOp, llvm::StringRef symbol);
    static RuntimeSequenceOp getForSymbolInDeviceOrError(DeviceOp deviceOp, llvm::StringRef symbol);
    llvm::LogicalResult verifyBeforeMaterialization();
  }];
  let extraClassDefinition = [{
  }];
}

#endif // AIE_OPS
