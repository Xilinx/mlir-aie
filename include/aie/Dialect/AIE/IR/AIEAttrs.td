//===- AIEAttrs.td -----------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_ATTRS
#define AIE_ATTRS

include "aie/Dialect/AIE/IR/AIE.td"
include "aie/Dialect/AIE/IR/AIETraceAttrs.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Overridden upstream attributes that return int instead of uint
//===----------------------------------------------------------------------===//

class AIETypedSignlessIntegerAttrBase<I attrValType, string retType,
                                      string descr>
    : SignlessIntegerAttrBase<attrValType, descr> {
  let returnType = retType;
  let convertFromStorage = "$_self.getValue().getSExtValue()";
}

def AIEI8Attr
    : AIETypedSignlessIntegerAttrBase<I8, "int8_t",
                                      "8-bit signless integer attribute">;
def AIEI16Attr
    : AIETypedSignlessIntegerAttrBase<I16, "int16_t",
                                      "16-bit signless integer attribute">;
def AIEI32Attr
    : AIETypedSignlessIntegerAttrBase<I32, "int32_t",
                                      "32-bit signless integer attribute">;
def AIEI64Attr
    : AIETypedSignlessIntegerAttrBase<I64, "int64_t",
                                      "64-bit signless integer attribute">;

//===----------------------------------------------------------------------===//
// AIE attributes.
//===----------------------------------------------------------------------===//

def CoreWire : I32EnumAttrCase<"Core", 0>;
def DMAWire : I32EnumAttrCase<"DMA", 1>;
def FIFOWire : I32EnumAttrCase<"FIFO", 2>;
def SouthWire : I32EnumAttrCase<"South", 3>;
def WestWire : I32EnumAttrCase<"West", 4>;
def NorthWire : I32EnumAttrCase<"North", 5>;
def EastWire : I32EnumAttrCase<"East", 6>;
def PLIOWire : I32EnumAttrCase<"PLIO", 7>;
def NOCWire : I32EnumAttrCase<"NOC", 8>;
def TraceWire : I32EnumAttrCase<"Trace", 9>;
def TileControlWire : I32EnumAttrCase<"TileControl", 10>;
def Controller32Wire : I32EnumAttrCase<"Controller32", 11>;
// AIE4 control-network ports of the 512-bit switch (vertical neighbours).
def NorthControlWire : I32EnumAttrCase<"NorthControl", 12>;
def SouthControlWire : I32EnumAttrCase<"SouthControl", 13>;
// AIE4 switch bridge: Switch32 is the port on the 512-bit switch, Switch512
// the one on the 32-bit switch.
def Switch32Wire : I32EnumAttrCase<"Switch32", 14>;
// AIE4 32-bit stream switch ports.
def Control32Wire : I32EnumAttrCase<"Control32", 15>;
def Trace32Wire : I32EnumAttrCase<"Trace32", 16>;
def South32Wire : I32EnumAttrCase<"South32", 17>;
def West32Wire : I32EnumAttrCase<"West32", 18>;
def North32Wire : I32EnumAttrCase<"North32", 19>;
def East32Wire : I32EnumAttrCase<"East32", 20>;
def PLIO32Wire : I32EnumAttrCase<"PLIO32", 21>;
def Switch512Wire : I32EnumAttrCase<"Switch512", 22>;
// AIE4 shim dedicated trace S2MM and control MM2S DMAs.
def DMATraceWire : I32EnumAttrCase<"DMATrace", 23>;
def DMAControlWire : I32EnumAttrCase<"DMAControl", 24>;

// Append new cases: the values are part of the C API and Python bindings.
def WireBundle
    : I32EnumAttr<"WireBundle", "Bundle of wires",
                  [CoreWire, DMAWire, FIFOWire, SouthWire, WestWire, NorthWire,
                   EastWire, PLIOWire, NOCWire, TraceWire, TileControlWire,
                   Controller32Wire, NorthControlWire, SouthControlWire,
                   Switch32Wire, Control32Wire, Trace32Wire, South32Wire,
                   West32Wire, North32Wire, East32Wire, PLIO32Wire,
                   Switch512Wire, DMATraceWire, DMAControlWire]> {

  let cppNamespace = "xilinx::AIE";
}

def CascadeDir : I32EnumAttr<"CascadeDir", "Directions for cascade",
                             [SouthWire, WestWire, NorthWire, EastWire]> {

  let cppNamespace = "xilinx::AIE";
}

def LockAction : I32EnumAttr<"LockAction", "lock acquire/release",
                             [I32EnumAttrCase<"Acquire", 0>,
                              I32EnumAttrCase<"AcquireGreaterEqual", 2>,
                              I32EnumAttrCase<"Release", 1>,
]> {

  let cppNamespace = "xilinx::AIE";
}

def LockBlocking : I32EnumAttr<"LockBlocking", "lock operation is blocking",
                               [I32EnumAttrCase<"NonBlocking", 0>,
                                I32EnumAttrCase<"Blocking", 1>]> {

  let cppNamespace = "xilinx::AIE";
}

def LockAcquireAttr : AttrDef<AIE_Dialect, "LockAcquire", []> {
  let mnemonic = "lock_acquire";
  let summary = "An acquire condition on a physical lock";
  let description = [{
    Identifies a lock by its owner tile and lock ID. The action uses the same
    `Acquire` and `AcquireGreaterEqual` cases as `aie.use_lock`. The value
    records the requested count; teardown checks whether a writable counter
    value can satisfy it.
  }];
  let parameters = (ins "int32_t":$column, "int32_t":$row, "int32_t":$lock_id,
      EnumParameter<LockAction>:$action, "int32_t":$value);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def CoreLockAcquiresAttr : AttrDef<AIE_Dialect, "CoreLockAcquires", []> {
  let mnemonic = "core_lock_acquires";
  let summary = "The known acquire conditions of a core";
  let description = [{
    Retains acquire conditions after core compilation removes `aie.use_lock`
    operations. `complete = true` declares that the list covers every acquire
    the core can issue. An empty complete list declares no acquires.
    `complete = false` records that some acquires are unknown.
  }];
  let parameters = (ins "bool":$complete,
      OptionalArrayRefParameter<"LockAcquireAttr">:$acquires);
  let assemblyFormat = "`<` `complete` `=` $complete `,` `acquires` `=` "
                       "`[` (`]`) : ($acquires^ `]`)? `>`";
}

def AIEArch
    : I32EnumAttr<"AIEArch", "AIE Architecture",
                  [I32EnumAttrCase<"AIE1", 1>, I32EnumAttrCase<"AIE2", 2>,
                   I32EnumAttrCase<"AIE2p", 3>, I32EnumAttrCase<"AIE2ps", 4>,
                   I32EnumAttrCase<"AIE4", 5>,
]> {

  let cppNamespace = "xilinx::AIE";
}

def AIETileType
    : I32EnumAttr<
          "AIETileType", "Type of AIE Tile",
          [I32EnumAttrCase<"CoreTile", 0>, I32EnumAttrCase<"MemTile", 1>,
           I32EnumAttrCase<"ShimNOCTile", 2>, I32EnumAttrCase<"ShimPLTile", 3>,
]> {

  let cppNamespace = "xilinx::AIE";
}

def AIEDevice
    : I32EnumAttr<
          "AIEDevice", "AIE Device",
          [I32EnumAttrCase<"xcvc1902", 1>, I32EnumAttrCase<"xcve2302", 2>,
           I32EnumAttrCase<"xcve2802", 3>, I32EnumAttrCase<"npu1", 4>,
           I32EnumAttrCase<"npu1_1col", 5>, I32EnumAttrCase<"npu1_2col", 6>,
           I32EnumAttrCase<"npu1_3col", 7>, I32EnumAttrCase<"npu2", 8>,
           I32EnumAttrCase<"npu2_1col", 9>, I32EnumAttrCase<"npu2_2col", 10>,
           I32EnumAttrCase<"npu2_3col", 11>, I32EnumAttrCase<"npu2_4col", 12>,
           I32EnumAttrCase<"npu2_5col", 13>, I32EnumAttrCase<"npu2_6col", 14>,
           I32EnumAttrCase<"npu2_7col", 15>, I32EnumAttrCase<"xcve3858", 16>,
           I32EnumAttrCase<"npu3", 17>, I32EnumAttrCase<"npu3_1col", 18>,
           I32EnumAttrCase<"npu3_2col", 19>,
]> {

  let cppNamespace = "xilinx::AIE";
}

def ObjectFifoPort : I32EnumAttr<"ObjectFifoPort", "Ports of an object FIFO",
                                 [I32EnumAttrCase<"Produce", 0>,
                                  I32EnumAttrCase<"Consume", 1>]> {
  let cppNamespace = "xilinx::AIE";
}

// The direction also selects the DMA engine: ControlMM2S and TraceS2MM are
// the shim control/trace DMAs. Values are stable; append new engines.
def DMAChannelDir
    : I32EnumAttr<"DMAChannelDir", "DMA Channel direction",
                  [I32EnumAttrCase<"S2MM", 0>, I32EnumAttrCase<"MM2S", 1>,
                   I32EnumAttrCase<"ControlMM2S", 2>,
                   I32EnumAttrCase<"TraceS2MM", 3>]> {
  let cppNamespace = "xilinx::AIE";
}

def BDDimLayoutAttr : AttrDef<AIE_Dialect, "BDDimLayout", []> {
  let mnemonic = "bd_dim_layout";
  let summary = [{
    Tuple encoding the stride and size of one dimension in an AIE2 n-dimensional
    buffer descriptor;
  }];

  let parameters = (ins "uint32_t":$size, "uint32_t":$stride);

  let assemblyFormat = "`<` struct(params) `>`";
}

def BDDimLayoutArrayAttr : ArrayOfAttr<
                               /*dialect*/ AIE_Dialect,
                               /*attrName*/ "BDDimLayoutArray",
                               /*attrMnemonic*/ "bd_dim_layout_array",
                               /*eltName*/ BDDimLayoutAttr.cppClassName>;

def BDDimLayoutArrayArrayAttr
    : ArrayOfAttr<
          /*dialect*/ AIE_Dialect,
          /*attrName*/ "BDDimLayoutArrayArray",
          /*attrMnemonic*/ "bd_dim_layout_array_array",
          /*eltName*/ BDDimLayoutArrayAttr.cppClassName>;

def BDPadLayoutAttr : AttrDef<AIE_Dialect, "BDPadLayout", []> {
  let mnemonic = "bd_pad_layout";
  let summary = [{
    Tuple encoding number of zeros before and after on that dimension in an AIE2
    n-dimensional buffer descriptor;
  }];

  let parameters = (ins "uint16_t":$const_pad_before,
      "uint16_t":$const_pad_after);

  let assemblyFormat = "`<` struct(params) `>`";
}

def BDPadLayoutArrayAttr : ArrayOfAttr<
                               /*dialect*/ AIE_Dialect,
                               /*attrName*/ "BDPadLayoutArray",
                               /*attrMnemonic*/ "bd_pad_layout_array",
                               /*eltName*/ BDPadLayoutAttr.cppClassName>;

// Per-segment, per-dimension padding for an objectFifo DMA endpoint.
def BDPadLayoutArrayArrayAttr
    : ArrayOfAttr<
          /*dialect*/ AIE_Dialect,
          /*attrName*/ "BDPadLayoutArrayArray",
          /*attrMnemonic*/ "bd_pad_layout_array_array",
          /*eltName*/ BDPadLayoutArrayAttr.cppClassName>;

def PacketInfoAttr : AttrDef<AIE_Dialect, "PacketInfo", []> {
  let mnemonic = "packet_info";
  let summary = "The header of a packet-switched stream";
  let description = [{
    One spelling of a packet header, from the request down to the hardware.

    `pkt_id` is optional so the attribute can describe a packet-switched
    connection before allocation has picked its header: `#aie.packet_info<>`
    asks for packet switching with any free id, `#aie.packet_info<pkt_id = 3>`
    pins the id. `--aie-objectfifo-allocate` fills the id in, so on an endpoint,
    a buffer descriptor or a runtime op the id is always assigned; those ops
    verify that.

    `pkt_type` defaults to 0 and is omitted when it is.

    ```
      aie.route from @src to [@dst] {packet = #aie.packet_info<pkt_id = 3>}
      aie.dma_bd(%buf : memref<16xi32>) {packet = #aie.packet_info<pkt_id = 3>}
    ```
  }];

  let parameters = (ins DefaultValuedParameter<"uint16_t", "0">:$pkt_type,
      OptionalParameter<"std::optional<uint16_t>">:$pkt_id);

  let assemblyFormat = "`<` struct(params) `>`";

  let extraClassDeclaration = [{
    /// Whether allocation has assigned the header id yet.
    bool isAssigned() const { return getPktId().has_value(); }

    /// The id of a header allocation has resolved. Every op below `aie.route`
    /// verifies its header is assigned, so readers at that level use this
    /// rather than re-checking.
    uint16_t assignedId() const {
      assert(isAssigned() && "packet header has no pkt_id");
      return *getPktId();
    }
  }];
}

def PacketInfoArrayAttr
    : TypedArrayAttrBase<PacketInfoAttr, "array of packet headers">;

def ConsumedByAttr : AttrDef<AIE_Dialect, "ConsumedBy", []> {
  let mnemonic = "consumed_by";
  let summary = "An output whose progress proves a shim input consumed";
  let description = [{
    Held in the `consumed_by` of a shim input: its `aie.route_endpoint` until
    `--aie-objectfifo-allocate`, its `aie.shim_dma_allocation` after.
    `--aie-objectfifo-verify` records one where the design proves that, once
    the host has received `R` bytes through `output` since the array was
    loaded, the input's first `G(R) * input_bytes / output_bytes` bytes have
    left the shim, taken by the tile they went to, so the transfers that sent
    them have finished. `G(R)` is `R`, or with a nonzero `granule_bytes` `g`,
    `R` rounded down to a multiple of `g`: the input's bytes then reach the
    output through a later segment of a join, whose drainer takes it only
    after the segments ahead of it in each object.
    `--aie-assign-runtime-sequence-bd-ids` credits that completion when an
    await retires a transfer on `output`. It assumes no other device's
    `aiex.configure` region writes this device's memory;
    `--aie-annotate-shim-sharing` drops the device's proofs where one does.

    The proof describes the array of the device holding it, or of `device`:
    `--aie-materialize-runtime-sequences` sets that on the copies it makes in
    another device, and BD id assignment credits it only while that device's
    PDI is loaded.

    With `sequence`, the proof holds within each dispatch of that runtime
    sequence, counting `R` and the input's bytes from the dispatch's start:
    the core between them makes one pass a dispatch, behind a lock the
    sequence sets once after writing the run-time parameters that pass reads.
    Shim sharing reads it for that sequence's transfers only; BD id
    assignment credits nothing from it, and
    `--aie-materialize-runtime-sequences` copies none.

    ```
      aie.shim_dma_allocation @in(%shim, MM2S, 0) {consumed_by = [
          #aie.consumed_by<output = @out, input_bytes = 256,
                           output_bytes = 6144>]}
    ```
  }];

  let parameters = (ins "::mlir::FlatSymbolRefAttr":$output,
      "int64_t":$input_bytes, "int64_t":$output_bytes,
      DefaultValuedParameter<"int64_t", "0">:$granule_bytes,
      OptionalParameter<"::mlir::FlatSymbolRefAttr">:$device,
      OptionalParameter<"::mlir::FlatSymbolRefAttr">:$sequence);

  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def ConsumedByArrayAttr
    : TypedArrayAttrBase<ConsumedByAttr,
                         "outputs whose progress proves a shim input consumed">;

def BDIterationAttr : AttrDef<AIE_Dialect, "BDIteration", []> {
  let mnemonic = "bd_iteration";
  let summary = [{
    Tuple encoding the iteration state of a buffer descriptor in
    true (element) values;
  }];

  let parameters = (ins "uint32_t":$size, "uint32_t":$stride,
      "uint32_t":$current);

  let assemblyFormat = "`<` struct(params) `>`";
}

def TraceBufferAttr : AttrDef<AIE_Dialect, "TraceBuffer", []> {
  let mnemonic = "trace_buffer";
  let summary = [{
    The runtime sequence argument that receives trace data;
  }];

  let description = [{
    `-aie-insert-trace-flows` sets this on every traced `aie.runtime_sequence`.
    `-aie-fuse-trace-buffers` reads it to find the argument. That pass grows the
    argument to cover the sequences this one calls, then writes the attribute
    back.

    `arg_index` indexes the block arguments of the sequence body. `offset` and
    `size` bound the bytes that the trace DMAs write inside that argument.
    `dedicated` is false when the trace shares an output buffer, which
    `aie.trace.host_config` requests with `reuse_output_buffer`.

    Write this attribute by hand to point tracing at an argument of your choice.
    The passes and the Python trace parser both read it.
  }];

  let parameters = (ins "uint32_t":$arg_index, "uint32_t":$offset,
      "uint32_t":$size, "bool":$dedicated);

  let assemblyFormat = "`<` struct(params) `>`";
}

def TraceSliceAttr : AttrDef<AIE_Dialect, "TraceSlice", []> {
  let mnemonic = "trace_slice";
  let summary = [{
    One design's byte range inside a shared trace buffer;
  }];

  let description = [{
    `-aie-fuse-trace-buffers` records one of these per `aiex.run` call site, in
    buffer order, on the calling `aie.runtime_sequence`. A host reads them to
    attribute each byte range of the trace buffer to the design that wrote it.

    `device` and `sequence` name the `aie.device` and the
    `aie.runtime_sequence` that the call site ran.
  }];

  let parameters = (ins StringRefParameter<"device symbol name">:$device,
      StringRefParameter<"runtime sequence symbol name">:$sequence,
      "uint32_t":$offset, "uint32_t":$size);

  let assemblyFormat = "`<` struct(params) `>`";
}

def TraceSliceArrayAttr
    : TypedArrayAttrBase<TraceSliceAttr, "array of trace buffer slices">;

def InitValuesArrayAttr
    : OptionalAttr<TypedArrayAttrBase<ElementsAttr, "array of ElementsAttr">>;

//===----------------------------------------------------------------------===//
// ObjectFifo pools and endpoints
//===----------------------------------------------------------------------===//

def ObjectFifoRelease
    : I32EnumAttr<"ObjectFifoRelease",
                  "ObjectFifo sending DMA task submission strategy",
                  [I32EnumAttrCase<"CycleBuffers", 0, "cycle_buffers">,
                   I32EnumAttrCase<"PushQueue", 1, "push_queue">]> {
  let cppNamespace = "xilinx::AIE";
  // The attribute class comes from ObjectFifoReleaseAttr below, which prints
  // the case by name rather than by number.
  let genSpecializedAttr = 0;
}

def ObjectFifoReleaseAttr
    : EnumAttr<AIE_Dialect, ObjectFifoRelease, "release_strategy"> {
  let summary = "Select cyclic DMA execution or core-issued send tasks";
  let description = [{
    Controls how an ObjectFifo's sending DMA receives work. `cycle_buffers`
    uses a cyclic BD chain synchronized by buffer locks. `push_queue` has the
    producer core submit a task for each released object, allowing several
    FIFOs to share one MM2S channel. Both strategies retain buffer-lock
    synchronization.

    This attribute can be attached to `aie.objectfifo` or its draining
    `aie.objectfifo.dma_endpoint`. See those operations for defaults and
    lowering requirements.
  }];
}

def ObjectFifoCorePushAttr : AttrDef<AIE_Dialect, "ObjectFifoCorePush", []> {
  let mnemonic = "core_push";
  let summary = "The MM2S tasks submitted by a core endpoint's releases";
  let description = [{
    DMA lowering attaches this attribute only to a filling core endpoint
    that submits `push_queue` tasks. `channel` names the MM2S queue on the
    core's tile; `bd_tags` identifies one sending descriptor per buffer slot.
    Core lowering uses this mapping after DMA lowering removes the DMA
    endpoint, then removes the core endpoint and this attribute.

    The corresponding `aie.dma_start` carries `core_pushes`, which prevents
    device configuration from submitting startup tasks.

    Example: `core_push = #aie.core_push<channel = 0, bd_tags = [4, 5]>`.
  }];
  let parameters = (ins "uint32_t":$channel,
      ArrayRefParameter<"int32_t">:$bd_tags);
  let assemblyFormat =
      "`<` `channel` `=` $channel `,` `bd_tags` `=` `[` $bd_tags `]` `>`";
}

def ObjectFifoRole
    : I32EnumAttr<"ObjectFifoRole",
                  "What an objectFifo endpoint does to its pool's buffers",
                  [I32EnumAttrCase<"Fill", 0, "fills">,
                   I32EnumAttrCase<"Drain", 1, "drains">]> {
  let cppNamespace = "xilinx::AIE";
}

def ObjectFifoLinkMode
    : I32EnumAttr<"ObjectFifoLinkMode",
                  "How an objectFifo link's participants share its objects",
                  [I32EnumAttrCase<"Space", 0, "space">,
                   I32EnumAttrCase<"Time", 1, "time">]> {
  let cppNamespace = "xilinx::AIE";
  let genSpecializedAttr = 0;
}

def ObjectFifoLinkModeAttr
    : EnumAttr<AIE_Dialect, ObjectFifoLinkMode, "link_mode">;

//===----------------------------------------------------------------------===//
// ObjectFifo transport
//===----------------------------------------------------------------------===//

def ObjectFifoTransportMode
    : I32EnumAttr<"ObjectFifoTransportMode",
                  "The hardware path an objectFifo's objects travel over",
                  [I32EnumAttrCase<"Auto", 0, "auto">,
                   I32EnumAttrCase<"SharedMem", 1, "shared_mem">,
                   I32EnumAttrCase<"DMA", 2, "dma">]> {
  let cppNamespace = "xilinx::AIE";
}

// Spelled in full, `#aie.packet_info<...>`, as on `aie.route`.
def PacketInfoField : OptionalParameter<"PacketInfoAttr"> {
  let parser = [{ [&]() -> ::mlir::FailureOr<PacketInfoAttr> {
    PacketInfoAttr packet;
    if (::mlir::failed($_parser.parseAttribute(packet)))
      return ::mlir::failure();
    return packet;
  }() }];
  let printer = "$_printer.printAttribute($_self)";
}

def ObjectFifoTransportAttr : AttrDef<AIE_Dialect, "ObjectFifoTransport", []> {
  let mnemonic = "transport";
  let summary = "Which hardware path carries an objectFifo's objects";
  let description = [{
    `auto` leaves the choice to `--aie-objectfifo-split`, which uses shared
    memory when both ends reach one memory module and nothing about the fifo
    forces DMAs. `shared_mem` and `dma` name a path, and split fails when it
    cannot be had.

    `packet` asks for the DMA path's stream connection to be packet-switched,
    sharing the stream with other packet flows rather than reserving a circuit.
    It is the same `#aie.packet_info` header the route and, after allocation,
    the endpoints and buffer descriptors carry: `#aie.packet_info<>` lets
    allocation pick the id, `#aie.packet_info<pkt_id = 3>` pins it. It belongs
    to `auto` and `dma`; on `auto` it only matters when the DMAs are used.

    `out_of_order = true` requires `packet` and selects receiving buffer
    descriptors through the packet header's `out_of_order_id`. This allows
    multiple packet FIFOs to share an S2MM channel. It changes descriptor
    selection, not packet arrival order. Like `packet`, it only applies when
    `auto` chooses DMA. The default is false. FIFOs pinned to the same
    receiving channel must explicitly set `out_of_order = true`.

    What drives each end (a DMA channel or a core stream port) is not part of
    the path; see `#aie.end_port`.

    Example:
    ```
      transport = #aie.transport<dma>
      transport = #aie.transport<dma, packet = #aie.packet_info<pkt_id = 3>>
      transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>
    ```
  }];

  let parameters = (ins EnumParameter<ObjectFifoTransportMode>:$mode,
      PacketInfoField:$packet,
      DefaultValuedParameter<"bool", "false">:$out_of_order);

  let assemblyFormat = "`<` $mode (`,` struct($packet, $out_of_order)^)? `>`";

  let genVerifyDecl = 1;
}

def TileAttr : AttrDef<AIE_Dialect, "Tile", []> {
  let mnemonic = "tile";
  let summary = "A tile, by column and row";
  let description = [{
    Stores physical tile coordinates in attribute metadata. The
    `aie.ctrl_pkt_multicast` attribute on an overlay device uses these
    coordinates to list destination tiles. Attribute metadata cannot contain
    references to `aie.tile` SSA values.

    Example:
    ```
      #aie.tile<0, 2>
    ```
  }];

  let parameters = (ins "int32_t":$col, "int32_t":$row);

  let assemblyFormat = "`<` $col `,` $row `>`";

  let extraClassDeclaration = [{
    TileID getTileID() const { return {getCol(), getRow()}; }
  }];
}

def ObjectFifoEndPortAttr : AttrDef<AIE_Dialect, "ObjectFifoEndPort", []> {
  let mnemonic = "end_port";
  let summary = "What drives one end of an objectFifo";
  let description = [{
    The port on the end's tile that the end uses, in the vocabulary of
    `aie.route_endpoint`: a `DMA` channel, or a `Core` stream port the core
    reads or writes directly.

    `DMA` without a channel leaves the channel to `--aie-objectfifo-allocate`;
    with one it pins it. A `Core` end names its stream port (0 or 1), holds no
    objects, and is only possible on a compute tile.

    Example:
    ```
      prod_port = #aie.end_port<DMA : 1>
      cons_ports = [#aie.end_port<Core : 0>, #aie.end_port<DMA>]
    ```
  }];

  let parameters = (ins EnumParameter<WireBundle>:$bundle,
      OptionalParameter<"std::optional<uint32_t>">:$channel);

  let assemblyFormat = "`<` $bundle (`:` $channel^)? `>`";

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    bool isCore() const { return getBundle() == WireBundle::Core; }

    /// The pinned DMA channel or the stream port, as a channel index.
    std::optional<int> channelIndex() const {
      if (std::optional<uint32_t> channel = getChannel())
        return static_cast<int>(*channel);
      return std::nullopt;
    }
  }];
}

def ObjectFifoEndPortArrayAttr
    : TypedArrayAttrBase<ObjectFifoEndPortAttr,
                         "one #aie.end_port per consumer">;

//===----------------------------------------------------------------------===//
// Generated AIE event enumerations
//===----------------------------------------------------------------------===//

include "AIEEventsAIE.td.inc"
include "AIEEventsAIE2.td.inc"
include "AIEEventsAIE2P.td.inc"
include "AIEEventsAIE4.td.inc"

#endif // AIE_ATTRS
