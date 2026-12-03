//===- AIEPasses.td ----------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIEX_PASSES
#define AIEX_PASSES

include "mlir/Pass/PassBase.td"

def AIEXToStandard : Pass<"aiex-standard-lowering", "mlir::ModuleOp"> {
  let summary = "Lower AIEX operations";
  let description = [{

    AIEX Npu Ops are removed.

  }];

  let constructor = "xilinx::AIEX::createAIEXToStandardPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEDecomposeLargeDmaBd
    : Pass<"aie-decompose-large-dma-bd", "AIE::DeviceOp"> {
  let summary = "Decompose oversized non-contiguous ND DMA transfers";
  let description = [{
    Splits `aiex.npu.dma_memcpy_nd` ops and task-path `aie.dma_bd` ops (inside
    `aiex.dma_configure_task` / `aiex.dma_configure_task_for`) whose constant
    ND wrap/stride encoding exceeds the hardware buffer-descriptor field limits
    (and that cannot be linearized because the access is non-contiguous) into
    one or more hardware-legal ND transfers that move exactly the same data.

    On the task path, sub-patterns are linked with `aie.next_bd` blocks inside
    the configure region; `bd_id` / `next_bd_id` are left for later passes to
    assign. Past the channel's task-queue depth, or when they need repeat
    counts of their own, each becomes a single-BD task instead; only the last
    issues the token, and their starts are interleaved with the starts issued
    alongside them. A task-path descriptor may give more than 4 dimensions if
    all are constant; ones that do not fold are split into a task per index.
    See "Running Out of Buffer Descriptors" in
    programming_guide/section-2/section-2d/DMATasks.md.

    Two techniques are used: dimension factoring (split an oversized dimension
    of size N=a*b across a free dimension slot) is preferred, falling back to
    slicing an oversized dimension into ceil(N/limit) sub-transfers with
    adjusted offsets. Contiguous oversized patterns are left untouched; they are
    handled by canonicalization to linear mode.
  }];

  let constructor = "xilinx::AIEX::createAIEDecomposeLargeDmaBdPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIESCFToControlFlow : Pass<"aie-scf-to-control-flow", "mlir::ModuleOp"> {
  let summary = "Lower scf to cf everywhere except inside runtime sequences";
  let description = [{
    Converts structured control flow (`scf`) to unstructured control flow
    (`cf`) throughout the module, with one exception: `scf` operations nested
    inside an `aie.runtime_sequence` are left untouched.

    A runtime sequence is `NoTerminator` and is lowered to a flat NPU
    instruction stream that has no notion of branches; its loops are instead
    resolved by the dedicated runtime-sequence lowering path (loop unrolling
    for compile-time-constant trip counts, or the dynamic EmitC path
    otherwise). Running the generic `convert-scf-to-cf` over a runtime
    sequence would both violate its `NoTerminator` block invariant (the ops
    following a lowered loop end up in a terminator-less block) and feed the
    flat NPU emitter control-flow ops it silently drops -- a miscompile.

    This pass is therefore a drop-in replacement for `convert-scf-to-cf` in
    pipelines that contain runtime sequences: core/host `scf` is lowered to
    `cf` as usual (e.g. before `aie-standard-lowering`), while runtime-sequence
    control flow is preserved for its own lowering.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECreateCores : Pass<"aie-create-cores", "AIE::DeviceOp"> {
  let summary = "Create CoreOp, MemOp, and FlowOp of AIE dialect";
  let description = [{
    Lower toplevel 'call' operations with implicit data movement into
    aie.core, aie.mem, and aie.flow operations with explicit data
    movement.  The tile tile associated with the operations is inferred
    based on the aie.x and aie.y attributes of the call operation. e.g.:
    ```
    func.func @aie_task(%arg0: memref<256xi32>, %arg1: i32) -> () {
      ...
      return
    }
    %a = constant 0 : i32
    func.call @aie_task(%buf, %a) { aie.x = 1, aie.y = 1 } : (memref<256xi32>, i32) -> ()

    ```
    will result in:
    ```
    %0 = AIE.tile(1, 1)
    %1 = AIE.buffer(%0) : memref<256xi32>
    %2 = AIE.buffer(%0) : memref<1xi32>
    %c0_i32 = constant 0 : i32
    %5 = AIE.core(%0) {
      ...
    }
    ```
    In this case, each argument to aie_task results in an explicit buffer accessed by the core.

  }];

  let constructor = "xilinx::AIEX::createAIECreateCoresPass()";
  let dependentDialects = ["mlir::func::FuncDialect", "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECreateLocks : Pass<"aie-create-locks", "AIE::DeviceOp"> {
  let summary = "Generate physical lock ops from logical lock (token) ops";
  let description = [{
    Tokens represent high-level buffer synchronization through a sequence of
    pipeline stages.  This pass lowers token operations into physical aie.lock
    operations.
  }];

  let constructor = "xilinx::AIEX::createAIECreateLocksPass()";
}

def AIEBroadcastPacket : Pass<"aie-lower-broadcast-packet", "AIE::DeviceOp"> {
  let summary =
      "Replace combination of broadcast and packet-switch by packet-flow";
  let description = [{
    Replace combination of broadcast and packet-switch by packet-flow
  }];

  let constructor = "xilinx::AIEX::createAIEBroadcastPacketPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEMulticast : Pass<"aie-lower-multicast", "AIE::DeviceOp"> {
  let summary = "Lower AIE.multicast operation to AIE.flow operations";
  let description = [{
    This pass replaces AIE.multicast operation with the equivalent number of AIE.flow
    operations. The lowered AIE.flow operations have the same source port but different
    destinations.
  }];

  let constructor = "xilinx::AIEX::createAIELowerMulticastPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerMemcpy : Pass<"aie-lower-memcpy", "AIE::DeviceOp"> {
  let summary = "Lower aie.memcpy operations to Flows and DMA programs";
  let description = [{
    aie.memcpy operations are an experimental high-level abstraction which
    move data from one buffer to another.
    This pass lowers them into appropriate aie.flow and aie.mem operations.
  }];

  let constructor = "xilinx::AIEX::createAIELowerMemcpyPass()";
  let dependentDialects = ["mlir::func::FuncDialect", "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEDmaToNpu : Pass<"aie-dma-to-npu", "AIE::DeviceOp"> {
  let summary = "Lower runtime-sequence DMA operations to NPU register writes";
  let description = [{
    Lowers `aiex.npu.dma_memcpy_nd`, `aiex.npu.dma_wait`, RTP and buffer
    descriptor writes, and `aiex.npu.push_queue` to register writes and syncs.

    Every path's pushes and syncs meet here, so the pass checks two things
    on all of them: it guards task-queue depth (`enforce-queue-depth`), and
    it rejects a runtime sequence that ends with a task-completion token
    outstanding on a channel some sequence of the device awaits. Such a token
    outlives the command, and the next command's await on that channel takes
    it and returns before its own transfer has finished.
  }];

  let options = [Option<
      "enforceQueueDepth", "enforce-queue-depth", "bool",
      /*default=*/"true",
      "Insert an aiex.npu.maskpoll before any npu.dma_memcpy_nd that could "
      "push onto a full DMA task queue. Mirrors the option of the same "
      "name on aie-assign-runtime-sequence-bd-ids, which covers the "
      "dma_start_task path.">];

  let constructor = "xilinx::AIEX::createAIEDmaToNpuPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIENpuToCert : Pass<"aie-npu-to-cert", "mlir::ModuleOp"> {
  let summary = "transform aiex.npu operations to aiex.cert operations";
  let description = [{
    This pass transforms low level aiex.npu operations contained in
    aie.runtime_sequence operations into aiex.cert operations enclosed in
    aiex.cert.job operations. The write32, maskwrite32, blockwrite and sync
    operations are supported.

    Referenced devices are absorbed into cert.section operations and removed
    from the output, keeping only the main device.

    On AIE4, where loading a PDI does not reset the array, generated
    configuration (the tagged `configure` sequence) starts with a partition
    reset (`aiex.npu.write_reset`). The main device's configuration becomes a
    cert.section of the device's name, loaded by a LOAD_PDI in job 1
    (`{cert.configure}`), so the uC skips it while the device is still loaded;
    a leading `aiex.npu.load_pdi` of the main device is that load. Multi-uC
    programs, and other targets, keep the configuration itself as job 1. A
    main device that both configures its own resources and configures other
    devices is an error, since their reset would undo its configuration.
  }];

  let options = [Option<"deviceName", "device-name", "std::string",
                        /*default=*/"\"main\"",
                        "Name of the main device to emit (other devices are "
                        "removed after absorption)">];

  let constructor = "xilinx::AIEX::createAIENpuToCertPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECertPages : Pass<"cert-legalize-pages", "AIE::DeviceOp"> {
  let summary = "Split cert jobs to fit into 8k pages";
  let description = [{
    This pass splits cert jobs into smaller jobs that fit into 8k pages.
    It is used to ensure that the generated code does not exceed the page size
    limit of the aiebu tools and cert firmware. After splitting, it moves job
    IDs that collide modulo 64 on a page to unused slots. A page with more
    than 64 jobs is an error.

    By default a page over the limit is cut about in half. With `fill-pages`
    the earlier page is filled as far as fits, minimising the page count.
  }];

  let options =
      [Option<
           "fillPages", "fill-pages", "bool", /*default=*/"false",
           "Cut an oversized page where the earlier page is as full as fits, "
           "instead of about in half">,
  ];

  let constructor = "xilinx::AIEX::createAIECertPagesPass()";
  let dependentDialects = ["mlir::func::FuncDialect", "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECertPerSiteSections
    : Pass<"aie-cert-per-site-sections", "AIE::DeviceOp"> {
  let summary = "Give every cert.load_pdi site a copy of its section";
  let description = [{
    aiebu rejects two `LOAD_PDI`s of one label in a column, and two section
    files of one name. This pass gives each `cert.load_pdi` site (in program
    order; section bodies are not entered) its own copy of the section it
    loads, labelled `<lower-case name>__site<n>` (aiebu folds labels to lower
    case), and retargets the load. All copies are cloned from one template
    whose job ids are renumbered 1..n per page, so they are byte-identical,
    get one id from `aie-cert-assign-pdi-ids`, and a repeated load is still
    skipped. The template is erased unless a `cert.preempt` still names it.

    Run it after `cert-legalize-pages` (it detects multi-uC programs by
    non-zero `cert.attach_to_group` ids) and before `aie-cert-assign-pdi-ids`.
    A section that loads another section, and a program on more than one uC
    (unless `multi-uc`), are errors.
  }];
  let constructor = "xilinx::AIEX::createAIECertPerSiteSectionsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
  let options = [Option<"multiUc", "multi-uc", "bool", /*default=*/"false",
                        "Experiment only: allow programs on more than one "
                        "microcontroller.",
                        "::llvm::cl::Hidden">];
}

def AIECertAssignPdiIds : Pass<"aie-cert-assign-pdi-ids", "AIE::DeviceOp"> {
  let summary = "Derive cert.load_pdi ids from the content of their sections";
  let description = [{
    Replaces the `pdi_id` of every `cert.load_pdi` (including nested ones)
    with a 32-bit id hashed from the content of the section it loads, so ids
    identify the configuration across ELFs rather than its position in a
    module (see `cert.load_pdi`).

    The hash (xxh3-128, domain "mlir-aie.cert.pdi.v3") walks the section body
    in IR order: op names, regions, blocks and attributes, job ids included.
    Labels and helper symbol names are not hashed: references are resolved to
    their definitions (uC-DMA chains, `memref.global` data, nested sections),
    and nested loads' `pdi_id`s are skipped, so equal content shares an id.

    The digest is folded to 32 bits, rehashing the reserved 0 and 0xFFFFFFFF.
    Two different sections that fold to one id and are loaded on the same uC
    are an error (a nested load inherits its section's uCs). Section labels
    must be unique. Collisions across compilations cannot be checked (about
    2^-32 per pair).

    Run after `cert-legalize-pages`, once section contents are final.
  }];

  let options = [Option<"testIdBits", "test-id-bits", "unsigned",
                        /*default=*/"32",
                        "Testing only: truncate ids to this many bits (>= 2) "
                        "to force collisions",
                        "::llvm::cl::Hidden">];

  let constructor = "xilinx::AIEX::createAIECertAssignPdiIdsPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECertVerify : Pass<"aie-cert-verify", "AIE::DeviceOp"> {
  let summary = "Verify CERT ordering/placement legality invariants";
  let description = [{
    This pass checks the firmware-imposed legality invariants on cert
    operations. It performs no IR
    mutation; it only emits diagnostics for illegal cert programs.

    The uC (microcontroller / CERT group) of a cert op is the `group_id` of
    its nearest enclosing `cert.attach_to_group`, or 0 if the op is at device
    level (not inside any `cert.attach_to_group`).

    Preemption rules (AIE4). Restoring a preempted command restores memtile
    data memory, then replays the section the uC loaded last:
    - every `cert.preempt` needs an earlier `cert.load_pdi` on its uC (a
      configure job is not a load);
    - in a device with a `cert.preempt`, no loaded section may write memtile
      data memory (the replay would clobber it), including a
      `cert.write32_d` with `address_is_reg`, whose address is unknown.
  }];

  let constructor = "xilinx::AIEX::createAIECertVerifyPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEMaterializeBDChains
    : Pass<"aie-materialize-bd-chains", "AIE::DeviceOp"> {
  let summary = "Concretize aie.bd_chain ops at aiex.start_task use sites";
  let description = [{
    Inlines pre-defined `aie.bd_chains` at `aiex.start_task` use sites to become `aiex.dma_configure_task` and `aiex.dma_start_task` ops.
  }];

  let constructor = "xilinx::AIEX::createAIEMaterializeBDChainsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEMaterializeRuntimeSequences
    : Pass<"aie-materialize-runtime-sequences", "mlir::ModuleOp"> {
  let summary = "Turn `aiex.configure` into configuration primitives and "
                "inline `aiex.run` calls";
  let description = [{
    Turns top-level `aiex.configure` into load PDI firmware instructions that set up the requested configuration.

    Inlines calls to other runtime sequences using `aiex.run` into the calling runtime sequence, resolving references within them to the device containing the definition.

    This pass requires ObjectFIFOs to be lowered first; apply the ObjectFIFO stateful transform before applying this pass.
  }];

  let constructor = "xilinx::AIEX::createAIEMaterializeRuntimeSequencesPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEFuseTraceBuffers : Pass<"aie-fuse-trace-buffers", "mlir::ModuleOp"> {
  let summary = "Give every traced sequence a slice of one fused trace buffer";
  let description = [{
    Trace lowering appends a trace buffer to each traced `aie.runtime_sequence`.
    It does not update the `aiex.run` call sites. These call sites are therefore
    one argument short.

    This pass gives each `aie.runtime_sequence` one trace buffer covering its
    own traces and those of every sequence it runs. It passes each `aiex.run` a
    `memref.subview` of that buffer, sized to the callee's claim. Every call
    site gets its own region, so a sequence that runs one design twice keeps the
    two traces apart. `aiex.configure` plays no part in the split: the buffer
    follows the `aiex.run` call graph, whether the calls reconfigure the array
    between them or repeat one design.

    A sequence's own traces take the front of its buffer, then each call site in
    turn. The pass records the layout as an `aie.trace_slices` array of
    `#aie.trace_slice`, and the buffer itself as `#aie.trace_buffer`. A host
    reads the slices to attribute each region to the design that wrote it.

    Run after the trace pipeline and before `-aie-materialize-runtime-sequences`.
  }];

  let constructor = "xilinx::AIEX::createAIEFuseTraceBuffersPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
}

def AIEResolveAddressPatchBuffers
    : Pass<"aie-resolve-address-patch-buffers", "AIE::DeviceOp"> {
  let summary = "Resolve an address patch's buffer operand to a buffer index";
  let description = [{
    Rewrites each `aiex.npu.address_patch` that names its host buffer by SSA
    value into the `arg_idx` form the targets emit. Adds the buffer's byte
    offset to `arg_plus`.

    Run after `-aie-materialize-runtime-sequences`. An index exists only in the
    sequence that holds the op. Inlining moves the op into that sequence.
  }];

  let constructor = "xilinx::AIEX::createAIEResolveAddressPatchBuffersPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
}

def AIENormalizeDMATaskGroups
    : Pass<"aie-normalize-dma-task-groups", "AIE::DeviceOp"> {
  let summary = "Make deferred DMA group endings explicit";
  let description = [{
    Removes `defer_completion` from awaits that end a group at another
    operation, an ineligible triple, or the block end. Each group then ends
    with an unmarked await. Concrete and symbolic configure tasks use the
    static allocator's eligibility checks.

    Run before canonicalization, inlining, or other rewrites can remove
    implicit group boundaries.
  }];
  let constructor = "xilinx::AIEX::createAIENormalizeDMATaskGroupsPass()";
}

def AIEAssignRuntimeSequenceBDIDs
    : Pass<"aie-assign-runtime-sequence-bd-ids", "mlir::ModuleOp"> {
  let summary =
      "Assign IDs to Buffer Descriptors Configured in the Runtime Sequence";
  let description = [{
    Gives each `aie.dma_bd` of an `aiex.dma_configure_task` in a runtime
    sequence a buffer descriptor id on its tile, in program order, and takes
    a task's ids back once it is known to have finished, for later tasks to
    reuse. The sequence must have one block with straight-line execution.
    The pipeline unrolls constant loops and folds constant branches before
    this pass. The allocator rejects runtime-valued `scf` ops.

    An await (`aiex.dma_await_task`, `aiex.npu.sync`, `aiex.npu.dma_wait`)
    takes the oldest completion token on its channel, which proves that push
    and every push queued ahead of it finished. `aiex.dma_free_task` releases
    a task's ids without waiting; reusing ids a free released with nothing
    proving the task finished is a warning (`warn-unsafe-bd-reuse`), as is an
    `aiex.npu.dma_memcpy_nd` that reprograms an id an earlier copy on the tile
    may still have in flight.

    A free's `after` dependencies, each finished at the free by its channel's
    tokens, show its task finished too; one not finished there is an error.

    An await on an output also finishes the input pushes its
    `#aie.consumed_by` proofs cover; a task carries its allocation's proofs
    through `alloc`.

    A sequence that ends with another device's PDI loaded leaves that array to
    the next dispatch, whose proofs count on a clean start, so the stretch
    since the latest load must balance under each proof that device's own
    stretches balance (the proofs it credits by): no more through an input
    than its output proves taken, the output not partway through a granule,
    no other traffic on their channels, and transfer sizes the pass can count.
    Otherwise the `aiex.npu.load_pdi` is an error. A proof a device's own
    stretches leave unbalanced (a lower bound its core takes beyond, as a head
    object read ahead of its rows) credits nothing there, so no stretch must
    balance under it. The pass takes the whole module, reading every device's
    proofs before rewriting any.

    Before allocating, the pass checks each channel's completion tokens (an
    await with no token to take would deadlock the host) and task queue
    (`enforce-queue-depth`).

    `defer_completion` on an await permits independent task triples to share
    a completion boundary. The allocator schedules compatible single-BD,
    single-start tasks within its current descriptor and queue limits. With
    `chain-tasks`, it links tasks on the same channel into chains that fit.
    It may reorder starts across channels and delay marked waits. The first
    unmarked await closes the group, including its task. Another operation or
    an ineligible triple ends the group before that operation. Every group
    transfer completes before the next operation outside the group.
    `aiex.dma_await_task` defines the producer's whole-group independence and
    progress contract. Tasks with explicit IDs, repeats, locks, or additional
    handle uses remain unchanged.
  }];

  let options =
      [Option<"chainTasks", "chain-tasks", "bool", /*default=*/"false",
              "Combine compatible tasks across deferrable awaits into chains "
              "that fit the available descriptor IDs.">,
       Option<
           "enforceQueueDepth", "enforce-queue-depth", "bool",
           /*default=*/"true",
           "Insert an aiex.npu.maskpoll before any dma_start_task that could "
           "push onto a full DMA task queue, so the sequence waits for a free "
           "slot instead of racing on drain timing. On by default: the stall "
           "only happens where the DMA cannot drain ahead of the pushes, which "
           "is exactly where the alternative is a dropped transfer. Targets "
           "that report no pollable occupancy register fall back to warning.">,
       Option<
           "warnUnsafeBdReuse", "warn-unsafe-bd-reuse", "bool",
           /*default=*/"true",
           "Warn when a BD id released by aiex.dma_free_task without any "
           "completion guarantee is later reused on the same tile, or an "
           "aiex.npu.dma_memcpy_nd reprograms an id an earlier copy may still "
           "have in flight. On by default; disable when completion is "
           "guaranteed through the compute core or another tile, which the "
           "runtime sequence cannot see.">,
       Option<"warnUnreleasedTransfers", "warn-unreleased-transfers", "bool",
              /*default=*/"true",
              "Warn when a straight-line runtime sequence leaves DMA transfers "
              "neither awaited nor freed. Completion established indirectly "
              "through "
              "computation or other channels may not be visible.">,
       Option<"reclaimBds", "reclaim-bds", "bool",
              /*default=*/"false",
              "When a tile runs out of BD ids, take them back from a started "
              "task that was never released and is not started again, instead "
              "of failing: one already proven finished (by an await, a poll or "
              "a consumed_by proof), or else, inserting an aiex.npu.maskpoll "
              "that proves it finished, one on a channel whose status can be "
              "polled that waits on no lock a later task releases. Emits a "
              "remark for each inserted poll. Off by default: the poll hangs "
              "if the task's completion depends, through a core or another "
              "tile, on a push issued after it.">];

  let constructor = "xilinx::AIEX::createAIEAssignRuntimeSequenceBDIDsPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIESplitLongRepeats : Pass<"aie-split-long-repeats", "AIE::DeviceOp"> {
  let summary = "Split a task start whose repeat count overflows a queue push";
  let description = [{
    Issues each `aiex.dma_start_task` whose constant repeat count is past the
    target's queue-push field as several starts of the same task: full-size
    ones first, then the remainder. Only the last keeps the task's token, so
    an await still completes after every pass. A runtime repeat count is left
    for `aie-dma-to-npu` to guard. A start on a task carried through `scf`
    control flow uses its own count, or else the count of the one configure
    the task can come from.

    Runs before `aie-assign-runtime-sequence-bd-ids`, which then counts one
    queue slot per start. A start that needs more pushes than the queue holds
    is a warning, since the sequence then waits for the channel to drain. One
    that needs more than `max-pushes` is an error.
  }];

  let options = [Option<"maxPushes", "max-pushes", "unsigned",
                        /*default=*/"1024",
                        "Most queue pushes one start may be split into">,
  ];

  let constructor = "xilinx::AIEX::createAIESplitLongRepeatsPass()";
  let dependentDialects = ["xilinx::AIEX::AIEXDialect"];
}

def AIEReserveRuntimeBDIDs
    : Pass<"aie-reserve-runtime-bd-ids", "AIE::DeviceOp"> {
  let summary =
      "Reserve runtime-sequence pinned BD ids for the static allocator";
  let description = [{
    Records the compile-time BD ids the runtime sequence pins, per tile, on
    each `aie.tile`: the `bd_id`s of `aiex.dma_configure_task` and
    `aiex.dma_configure_task_for` BDs, and the `id` of each
    `aiex.npu.dma_memcpy_nd`. An id goes in `aiex.reserved_bd_ids` when it is
    reserved in every BD pool of the tile that holds it, which is the case on
    tiles with a single pool, for ids only one pool holds (an AIE4 shim bank),
    and for ids whose channel is unknown. An id only
    the pinning channel's private pool should give up goes in
    `aiex.reserved_channel_bd_ids`, a dictionary from `<direction>_<channel>`
    (e.g. `MM2S_0`) to ids. The static allocator (`aie-assign-bd-ids`) runs in
    the AIE dialect and cannot walk AIEX ops, so it reads these attributes to
    keep its auto-assignment off ids the runtime sequence already claimed.
  }];

  let constructor = "xilinx::AIEX::createAIEReserveRuntimeBDIDsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEUnrollRuntimeSequenceLoops
    : Pass<"aie-unroll-runtime-sequence-loops", "AIE::DeviceOp"> {
  let summary = "Unroll constant-bound loops in runtime sequences";
  let description = [{
    Fully unrolls `scf.for` loops with compile-time-constant trip counts that
    appear inside `aie.runtime_sequence` bodies.

    Runs before `aie-assign-runtime-sequence-bd-ids` so BD-ID allocation sees
    straight-line IR: configure operations in each loop iteration can receive
    individual BD IDs after unrolling.

    Runtime-bound loops (non-constant trip count) are left in place for the
    dynamic EmitC lowering path.
  }];

  let constructor = "xilinx::AIEX::createAIEUnrollRuntimeSequenceLoopsPass()";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerDynamicBDPool : Pass<"aie-lower-dynamic-bd-pool", "AIE::DeviceOp"> {
  let summary =
      "Lower runtime-bound DMA task allocation to a runtime BD free-list pool";
  let description = [{
    The dynamic counterpart to `aie-assign-runtime-sequence-bd-ids`. That pass
    requires straight-line IR and rejects runtime-bound `scf.for`; this pass
    handles the runtime-bound case by keeping the loop rolled and drawing buffer
    descriptor IDs from a per-tile runtime free-list pool.

    For each `dma_configure_task` it inserts an `aiex.dma_bd_pool_pop` and routes
    the popped SSA `bd_id` into the BD's lowering; each `dma_free_task` and the
    recycling half of a `dma_await_task` becomes an `aiex.dma_bd_pool_push` of
    the matching ID (matched through the def-use / scf.for iter_args chain).

    Runs only on the dynamic EmitC path, after `aie-unroll-runtime-sequence-
    loops` has removed every constant-trip loop, so any surviving `scf.for` is
    genuinely runtime-bound. v1 supports single-BD tasks; multi-BD chains under a
    runtime loop are diagnosed.
  }];

  let options =
      [Option<
           "enforceQueueDepth", "enforce-queue-depth", "bool",
           /*default=*/"true",
           "Insert an aiex.npu.maskpoll before any dma_start_task in a "
           "runtime-bound loop that could push onto a full DMA task queue. "
           "The same option as on aie-dma-to-npu and "
           "aie-assign-runtime-sequence-bd-ids, covering the one path neither "
           "of those reaches: a loop this pass deliberately keeps rolled.">,
       Option<
           "warnUnsafeBdReuse", "warn-unsafe-bd-reuse", "bool",
           /*default=*/"true",
           "Warn when a dma_free_task releases a buffer descriptor id with no "
           "completion guarantee, so the runtime pool could hand it straight "
           "back out before hardware has finished the freed transfer. The "
           "same default-on option as on "
           "aie-assign-runtime-sequence-bd-ids: the pass can only reason "
           "within the runtime sequence, so a design that proves completion "
           "through the compute core or another tile looks unsafe without "
           "being so.">];

  let constructor = "xilinx::AIEX::createAIELowerDynamicBDPoolPass()";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEDMATasksToNPU : Pass<"aie-dma-tasks-to-npu", "AIE::DeviceOp"> {
  let summary = "Lower configured DMA tasks to NPU instructions";
  let description = [{
    A task whose one buffer descriptor has a runtime size or length moves
    nothing when that value is 0, and a 0-length descriptor must not reach
    the hardware. Where the task's starts and awaits share its block, its
    descriptor write, queue pushes and syncs go under one `scf.if` on every
    such value being nonzero, so the dispatch skips them together.
  }];

  let constructor = "xilinx::AIEX::createAIEDMATasksToNPUPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::ub::UBDialect", "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIESubstituteShimDMAAllocations
    : Pass<"aie-substitute-shim-dma-allocations", "AIE::DeviceOp"> {
  let summary = "Replace symbolic references to `aie.shim_dma_allocation` ops "
                "with their `(tile, direction, channel)` triple";

  let constructor = "xilinx::AIEX::createAIESubstituteShimDMAAllocationsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECtrlPacketToDma : Pass<"aie-ctrl-packet-to-dma", "AIE::DeviceOp"> {
  let summary = "Deliver control packets with DMA tasks";
  let description = [{
    Streams unicast control packets through their column's control channel.
    A multicast uses the allocation symbol in its overlay declaration.
    Consecutive packets to one destination go in one transfer where the target
    supports it. Each transfer has one buffer descriptor. The descriptor ends
    its stream packet; the switches route each stream packet by its first header.

    Each batch uses one configure/start/await triple. `chain-bds` permits
    chains on one channel for the same destination or independent writes.
    `parallel-shims` permits independent
    destinations to share completion. The descriptor allocator owns queue
    capacity, descriptor IDs, scheduling, and chain formation.

    The shared packet interval contract supplies independence and delivery
    boundaries. Hardware barriers and other runtime operations complete every
    preceding transfer. Compiler-only barriers retain packet order but permit
    consecutive packets with the same destination to share a transfer.
    The pass closes a preceding deferred DMA group before replacing a packet
    or erasing a packet barrier.

    Distinct multicast routes may share completion when their destination
    lists are disjoint across the entire interval. Overlapping multicast
    routes require separate completion, including nonadjacent routes.
    A multicast and unicast require separate completion unless their destination
    words are disjoint within an ordinary-write interval. These permissions
    end at an interval boundary when the interval contains multicast packets.
    The control overlay must deliver these transfers without application
    interference. This pass does not analyze application execution or routes.
  }];

  let options = [Option<"chainBds", "chain-bds", "bool", /*default=*/"false",
                        "Permit allocation to chain consecutive transfers on "
                        "one shim channel">,
                 Option<"parallelShims", "parallel-shims", "bool",
                        /*default=*/"false",
                        "Permit independent shim channels to share a "
                        "completion boundary">,
  ];

  let constructor = "xilinx::AIEX::createAIECtrlPacketToDmaPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECtrlPacketInferTiles
    : Pass<"aie-ctrl-packet-infer-tiles", "AIE::DeviceOp"> {
  let summary = "Infer aie.tile ops from aiex.control_packet addresses";

  let constructor = "xilinx::AIEX::createAIECtrlPacketInferTilesPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerSetLock : Pass<"aie-lower-set-lock", "AIE::DeviceOp"> {
  let summary = "Lowers all aiex.set_lock operations to npu.write32Op";

  let constructor = "xilinx::AIEX::createAIELowerSetLockPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerDmaChannelReset
    : Pass<"aie-lower-dma-channel-reset", "AIE::DeviceOp"> {
  let summary =
      "Lowers aiex.dma_channel_reset(_for) to npu.maskwrite32 + re-arm, and "
      "aiex.dma_channel_rearm_for to start-queue pushes";
  let description = [{
    Two concerns, one pass (kept together like the other reset lowerings):

    - Each `aiex.dma_channel_reset_for @fifo` is first expanded, via the fifo's
      `aie.objectfifo_rearm_binding`, into the resident re-arm of its non-shim
      channels: an `aiex.dma_channel_reset` per channel, an `aiex.set_lock` per
      producer/consumer lock, and an `aiex.npu.push_queue` START_QUEUE re-push
      per channel (head BD id + repeat read straight off the binding, populated
      by `--aie-assign-bd-ids`).
    - Each `aiex.dma_channel_rearm_for [@fifo, ...]` becomes one
      `aiex.npu.push_queue` per distinct non-shim channel its fifos' bindings
      name: no reset and no lock writes.
    - Every `aiex.dma_channel_reset` -- standalone or just emitted above -- is
      then lowered to the `aiex.npu.maskwrite32` reset pulse.

    The emitted `set_lock` / `push_queue` are lowered later by
    `--aie-lower-set-lock` / `--aie-dma-to-npu`, so run this before them.
  }];
  let constructor = "xilinx::AIEX::createAIELowerDmaChannelResetPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerCoreReset : Pass<"aie-lower-core-reset", "AIE::DeviceOp"> {
  let summary = "Lowers all aiex.core_reset operations to npu.maskwrite32";
  let constructor = "xilinx::AIEX::createAIELowerCoreResetPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEVerifyRuntimeRearm : Pass<"aie-verify-runtime-rearm", "AIE::DeviceOp"> {
  let summary =
      "Experimental, opt-in: reject an aiex.dma_channel_reset whose "
      "objectFIFO lock is never re-armed (a necessary, not sufficient, "
      "condition for a safe reset)";
  let constructor = "xilinx::AIEX::createAIEVerifyRuntimeRearmPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIELowerScratchpadParameters
    : Pass<"aie-lower-scratchpad-parameters", "mlir::ModuleOp"> {
  let summary =
      "Lower scratchpad parameter ops and emit parameter-sync preambles";
  let description = [{
    Lowers `aiex.scratchpad_parameter` and `aiex.read_scratchpad_parameter`
    ops into concrete scratchpad-based communication between host and AIE
    cores.

    Assigns globally-unique state table indices to every
    `aiex.scratchpad_parameter` in the module (indices in [0, 32), since the
    scratchpad is a single hardware resource shared by all PDIs loaded by a
    runtime sequence). Creates per-core buffers for each
    `aiex.read_scratchpad_parameter` usage. Automatically emits a
    parameter-sync preamble driven by the `emit_parameter_sync_preamble`
    attribute on `aie.core` and `aie.runtime_sequence`:
    - In each qualifying core: inserts `aie.lock` + `aie.use_lock(Acquire, 1)`.
    - In each qualifying runtime sequence: inserts `aiex.npu.create_scratchpad`,
      per-parameter `aiex.npu.write32` + `aiex.npu.update_from_scratchpad`,
      and `aiex.set_lock` for each core lock, after the last top-level
      `aiex.npu.load_pdi` (or first, if the sequence loads no PDI).

    Sets a `kind` attribute on each `aiex.scratchpad_parameter` based on how
    it is used: `core` if read by `aiex.read_scratchpad_parameter`, `addr` if
    used as a DMA `offset_parameter`. A parameter may not be used as both. A
    DMA `length_parameter` works with either kind and makes an otherwise
    unused parameter `addr`; a core-kind length gets `length_core_encoded`.

    Optionally emits a `params.txt` file describing every parameter in the
    module (name, global state_table_idx, type, and kind).
  }];

  let constructor = "xilinx::AIEX::createAIELowerScratchpadParametersPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
  ];
  let options = [Option<"outputParamsFile", "output-params-file", "std::string",
                        /*default=*/"\"\"",
                        "Path to write the parameter layout file to.">];
}

def AIETransformBfpTypes : Pass<"aie-transform-bfp-types", "AIE::DeviceOp"> {
  let summary = "Transform bfp types to standard builtin types";

  let description = [{
      Lowers bfp types to standard builtin types.
      Adapts operations as necessary to accomodate for bfp data movement.
  }];

  let constructor = "xilinx::AIEX::createAIETransformBfpTypesPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIETxnToControlPacket : Pass<"aie-txn-to-ctrl-packet", "AIE::DeviceOp"> {
  let summary = "Convert transaction operations to control packet operations";

  let constructor = "xilinx::AIEX::createAIETxnToControlPacketPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIECoalesceControlPackets
    : Pass<"aie-coalesce-control-packets", "AIE::DeviceOp"> {
  let summary = "Merge adjacent control-packet writes";
  let description = [{
    Combines adjacent writes with consecutive addresses and matching
    destinations and header settings inside ordinary-write intervals.
    The merged payload stays within one aligned four-word line.
  }];
  let constructor = "xilinx::AIEX::createAIECoalesceControlPacketsPass()";
  let dependentDialects = ["xilinx::AIEX::AIEXDialect"];
}

def AIELegalizeControlPacket
    : Pass<"aie-legalize-ctrl-packet", "AIE::DeviceOp"> {
  let summary = "Legalize control packet operations for target";
  let description = [{
    Splits each write payload into packets that each stay within one aligned
    line of as many words as one packet carries: 4 words, or 16 on AIE4.
  }];

  let constructor = "xilinx::AIEX::createAIELegalizeControlPacketPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEReorderCtrlPacketsByTile
    : Pass<"aie-reorder-ctrl-packets-by-tile", "mlir::ModuleOp"> {
  let summary = "Order ordinary control writes and remove overwritten words";
  let description = [{
    Groups independent packets by destination while retaining each
    destination's action order and multiplicity.
    Retains the last value for each ordinary unicast word and orders surviving
    packets by address inside ordinary-write intervals. Barriers, ordered
    actions, header changes, and other operations end each interval.
    Run before multicast selection and adjacent-write coalescing.

    `address-order` and `eliminate-dead-writes` select each transformation
    independently. Address ordering without elimination partitions each
    sequence at overlapping writes to retain their order.
  }];
  let options = [Option<"addressOrder", "address-order", "bool",
                        /*default=*/"true", "Sort ordinary writes by address">,
                 Option<"eliminateDeadWrites", "eliminate-dead-writes", "bool",
                        /*default=*/"true", "Remove overwritten words">];
  let constructor = "xilinx::AIEX::createAIEReorderCtrlPacketsByTilePass()";
  let dependentDialects = ["xilinx::AIEX::AIEXDialect"];
}

def AIEDedupCtrlPacketMulticast
    : Pass<"aie-dedup-ctrl-packet-multicast", "mlir::ModuleOp"> {
  let summary = "Send the control packets a multicast's tiles share once";
  let description = [{
    Replaces equal per-destination prefixes inside ordinary-write or independent
    action intervals. Each destination retains its action order and multiplicity.
    The overlay declares destination groups in `aie.ctrl_pkt_multicast`.
    DMA lowering owns delivery ordering and completion.
  }];

  let constructor = "xilinx::AIEX::createAIEDedupCtrlPacketMulticastPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

def AIEExpandLoadPdi : Pass<"aie-expand-load-pdi", "mlir::ModuleOp"> {
  let summary =
      "Expand load_pdi operations to explicit configuration sequences";
  let description = [{
    This pass transforms `load_pdi { device_ref = @device }` operations.

    By default (`ctrl-pkt = false`), each op is replaced with:
    1. A `load_pdi { device_ref = @empty_N }` op (loading an empty device,
       which causes a device reset).
    2. An `aiex.npu.write_config @device` op, whose register writes the NPU
       translation emits from the device, generating them once however many
       times the device is reloaded. With `inline-config = true`, the
       `aiex.npu.write32`/`aiex.npu.blockwrite` ops of those writes instead.

    With `ctrl-pkt = true`, each op is replaced with:
    1. A `load_pdi { device_ref = @ctrl_pkt_overlay }` op, which loads the
       column control packet overlay needed to stream further configuration
       as control packets.
    2. A sequence of `aiex.npu.control_packet` ops that configure the device.

    The configuration operations are generated by converting the referenced
    device's configuration to a transaction binary and then disassembling it
    into MLIR operations.

    This pass is intended to run after runtime sequence materialization
    (i.e., after `aiex.configure` ops have been turned into
    `aiex.npu.load_pdi`).

    With `teardown = true`, each configuration undoes what it enabled before
    the next `load_pdi`, or at the sequence's end: with an
    `aiex.npu.write_teardown @device`, or with control packets for a control
    packet configuration. Only a sequence's first configuration, or one after a
    configuration of the other kind, keeps its reset or overlay load. With
    `init-entry = true` as well, a device whose sequences all end on
    configurations of one kind gets an argument-free `reconfig_init` runtime
    sequence holding that kind's preload, which the host runs before the
    others.

    The pass completes supported in-flight core lock acquires before
    reconfiguration. It warns and omits lock draining for unknown acquires,
    incompatible values, or multiple possible core waiters on one lock.
    These cases require explicit PDI resets.

    A teardown cannot drain a DMA that sends without end: a tile or memtile
    MM2S channel whose BD chain loops, where every lock count the loop takes is
    given back by such loops or by cores looping without end (a branch back to
    its own blocks, or an scf.while whose condition is true) on counts such
    loops give (a lockless loop, as a buffer kept on chip streams, takes
    none). When a run ends, the stream switches and DMAs still
    hold words it sent that nothing took, and they reach whatever the next
    configuration routes through them. So under teardown a configuration
    holding such a DMA is not torn down, and the configuration after it keeps
    its reset or overlay load, of the copy the firmware did not load last; a
    sequence whose last configuration holds one ends with one, and a device
    with a sequence loading one gets no `reconfig_init`.

    A sequence whose first and last reset (or overlay load) name the same PDI
    gets one more of the other, so the next dispatch's first load is not skipped
    as cached. Under teardown no other sequence needs this.

    A reset between two configurations that each hold a buffer `resident` on
    the same `memref.global` is an error, as it clears the array underneath
    that buffer. That includes the reset between a sequence's last
    configuration and its first when the host runs it again. Every load_pdi
    resets the array unless the firmware skips it as the PDI it loaded last;
    under `teardown`, an expanded load resets it only through its preload.

    On AIE4, loading a PDI does not reset the array, so the reset is an
    `aiex.npu.write_reset` and no empty device or trailing reset is emitted.
    Expansion to control packets (which cannot carry the reset) is refused, as
    is expansion in a device holding a `cert.preempt`, since restoring a
    preempted command replays the last loaded section, not inline writes.
  }];

  let constructor = "xilinx::AIEX::createAIEExpandLoadPdiPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
  let options =
      [Option<"clCtrlPkt", "ctrl-pkt", "bool", /*default=*/"false",
              "If true, lower each load_pdi to an @ctrl_pkt_overlay load_pdi "
              "followed by aiex.npu.control_packet ops instead of write32/"
              "blockwrite ops with an empty-device reset.">,
       Option<"clInlineConfig", "inline-config", "bool", /*default=*/"false",
              "If true, write each reloaded device's configuration and "
              "teardown as write32/blockwrite ops rather than an "
              "aiex.npu.write_config and aiex.npu.write_teardown.">,
       Option<"clTeardown", "teardown", "bool", /*default=*/"false",
              "If true, each configuration undoes what it enabled once it is "
              "done, and only the first configuration of a runtime sequence "
              "keeps its reset.">,
       Option<"clInitEntry", "init-entry", "bool", /*default=*/"false",
              "If true (requires teardown), the one reset moves to an "
              "argument-free `reconfig_init` runtime sequence per device.">,
  ];
}

def AIEXInlineTraceConfig : Pass<"aie-inline-trace-config", "AIE::DeviceOp"> {
  let summary = "Inline trace configuration and generate NPU writes";
  let description = [{
    Replaces aie.trace.start_config operations by:
    1. Looking up the referenced trace.config symbol
    2. Resolving register/field names using RegisterDatabase
    3. Encoding bitfield values
    4. Merging multiple field writes to same register
    5. Generating aiex.npu.write32 operations with col/row preserved
  }];

  let constructor = "xilinx::AIEX::createAIEXInlineTraceConfigPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect",
  ];
}

#endif
