//===- CERTOps.td ------------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CERT_OPS
#define CERT_OPS

// A CERT microcontroller register index: r0..r7 are local to a job and
// r8..r23 are shared by all jobs.
def AIEX_CertRegisterAttr
    : ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<23>]>;

def AIE_CertUcDmaChainOp
    : AIEX_Op<
          "cert.uc_dma_chain", [HasParent<"AIE::DeviceOp">, AIESymbol,
                                SingleBlockImplicitTerminator<"AIE::EndOp">]> {
  let summary = "uC DMA Chain operation";
  let description = [{
    This operation defines a chain of uC DMA buffer descriptors. It contains a
    single region where the buffer descriptors can be specified. A chain is
    defined at device level; uC DMA operations in any controller group refer
    to it by name.

    Example:
    ```
      cert.uc_dma_chain @dma_chain {
        aiex.uc_dma_bd 0x600400, 0x20400, 128, true, false, false
        ...
      }
    ```
  }];
  let arguments = (ins OptionalAttr<SymbolNameAttr>:$sym_name);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{
    ($sym_name^)? $body attr-dict
  }];
}

def AIE_CertUcDmaBdOp
    : AIEX_Op<"cert.uc_dma_bd", [HasParent<"CertUcDmaChainOp">]> {
  let summary = "A DMA Buffer Descriptor for uC-DMA";
  let description = [{
    Defines a uC-DMA buffer descriptor within a chain. The descriptor specifies
    how the uC-DMA should transfer data from a remote address to a local address.

    - `remote_address`: Symbol reference to the data to be written
    - `local_address`: Address in the AIE array register that uC-DMA will access
    - `length`: Number of 32-bit words to transfer
    - `next_bd`: Flag indicating if this is the last uC-DMA BD in the chain
      (true if there are more BDs following, false if this is the last)

    Example:
    ```mlir
      cert.uc_dma_chain @dma_chain {
        aiex.cert.uc_dma_bd @mem01_bd0, 0x20400, 8, true
        aiex.cert.uc_dma_bd @mem01_bd1, 0x20420, 8, true
        aiex.cert.uc_dma_bd @mem11_bd0, 0x40400, 8, false
      }
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$remote_address,
      I32Attr:$local_address, I32Attr:$length, BoolAttr:$next_bd);
  let results = (outs);
  let assemblyFormat = [{
    $remote_address `,` $local_address `,` $length `,` $next_bd  attr-dict
  }];
}

def AIE_CertPageOp
    : AIEX_Op<"cert.page", [ParentOneOf<["AIE::DeviceOp", "CertAttachToGroupOp",
                                         "CertSectionOp"]>,
                            SingleBlockImplicitTerminator<"AIE::EndOp">]> {
  let summary = "A control code page";
  let description = [{
    This operation represents a page of control code. Pages are the basic unit
    of control code organization, with a maximum size of 8192 bytes. A page may
    contain one or more jobs along with their associated data; jobs within a
    page are cooperatively scheduled (see `cert.job`), while pages of a given
    microcontroller execute strictly in order.

    Corresponds to the `.eop` (end of page) directive in assembly.

    The optional `placement` attribute selects the microcontroller (CERT group /
    uC id) that runs this page. It is a resolved group id — use the target
    model's `getUcGroupId(col, half)` to compute it rather than deriving it by
    hand. When absent, the page defaults to group 0 (col0/uC0). A later pass lowers
    `placement` to an enclosing `cert.attach_to_group`.

    Example:
    ```
      cert.page {
        cert.job(0) {
          cert.write32(0x1000, 42)
        }
      }

      // placed on microcontroller (group) 2:
      cert.page {
        cert.job(1) {
          cert.write32(0x2000, 43)
        }
      } {placement = 2 : i32}
    ```
  }];
  let arguments = (ins OptionalAttr<I32Attr>:$placement);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ $body attr-dict }];
  let builders = [
      // Convenience builder for an unplaced page (defaults to group 0), keeping
      // the previous no-argument call sites valid.
      OpBuilder<(ins), [{
      build($_builder, $_state, /*placement=*/nullptr);
    }]>];
}

def AIE_CertJobOp
    : AIEX_Op<"cert.job", [ParentOneOf<["AIE::DeviceOp", "CertAttachToGroupOp",
                                        "CertPageOp", "CertSectionOp"]>,
                           SingleBlockImplicitTerminator<"AIE::EndOp">]> {
  let summary = "Start a job with a given job ID";
  let description = [{
    This operation starts a job identified by the given job ID.

    The job ID is a *label*, not an execution or emission order: it must be
    unique modulo 64 among jobs on the same page, because the CERT firmware
    indexes its 64 job contexts by job_id % 64. `cert-legalize-pages` may
    reassign IDs to meet this. It is NOT a priority. Emission order and
    execution order are both determined by textual (IR) order: within a page
    the firmware starts jobs in textual order (running each until it blocks or
    ends), and between pages on one uC execution is strictly sequential.
    Emitters must therefore preserve IR order and must not sort jobs by job_id.

    Example:
    ```
      cert.job(42) {
        ...
      }
    ```
  }];
  let arguments = (ins I32Attr:$job_id);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $job_id `)` $body attr-dict }];
  let extraClassDeclaration = [{
    /// Job contexts in the firmware; a page holds at most this many jobs.
    static constexpr unsigned NumSlots = 64;
    int getJobID() { return getJobId(); }
  }];
}

def AIE_CertWrite32Op : AIEX_Op<"cert.write32", [HasParent<"CertJobOp">]> {
  let summary = "Write a 32-bit value to a specified address";
  let description = [{
    This operation writes a 32-bit value to a specified address.

    Example:
    ```
      cert.write32(0x1000, 42)
    ```
  }];
  let arguments = (ins UI32Attr:$address, UI32Attr:$value);
  let assemblyFormat = [{
    `(` $address `,` $value `)` attr-dict
  }];
}

def AIE_CertWrite32DOp : AIEX_Op<"cert.write32_d", [HasParent<"CertJobOp">]> {
  let summary = "Write a 32-bit value, taking the address or value from a "
                "register";
  let description = [{
    Like `cert.write32`, but `address` and `value` may each name a register
    instead of an immediate. With `address_is_reg`, `address` is a register
    index r0..r23 holding the address; with `value_is_reg`, `value` is a
    register index holding the value.

    Example:
    ```
      cert.write32_d(3, 5) {address_is_reg}
    ```
  }];
  let arguments = (ins UI32Attr:$address, UI32Attr:$value,
      UnitAttr:$address_is_reg, UnitAttr:$value_is_reg);
  let assemblyFormat = [{
    `(` $address `,` $value `)` attr-dict
  }];
  let hasVerifier = 1;
}

def AIE_CertRead32Op : AIEX_Op<"cert.read32", [HasParent<"CertJobOp">]> {
  let summary = "Read a 32-bit value from an address into a register";
  let description = [{
    Reads the 32-bit value at `address` into register `value`.

    Example:
    ```
      cert.read32(1, 0x1000)
    ```
  }];
  let arguments = (ins AIEX_CertRegisterAttr:$value, UI32Attr:$address);
  let assemblyFormat = [{
    `(` $value `,` $address `)` attr-dict
  }];
}

def AIE_CertRead32DOp : AIEX_Op<"cert.read32_d", [HasParent<"CertJobOp">]> {
  let summary = "Read a 32-bit value from a register-held address into a "
                "register";
  let description = [{
    Reads the 32-bit value at the address held in register `address` into
    register `value`.

    Example:
    ```
      cert.read32_d(0, 1)
    ```
  }];
  let arguments = (ins AIEX_CertRegisterAttr:$address,
      AIEX_CertRegisterAttr:$value);
  let assemblyFormat = [{
    `(` $address `,` $value `)` attr-dict
  }];
}

def AIE_CertMaskWrite32Op
    : AIEX_Op<"cert.maskwrite32", [HasParent<"CertJobOp">]> {
  let summary = "Write a masked 32-bit value to a specified address";
  let description = [{
    This operation writes a masked 32-bit value to a specified address.

    Example:
    ```
      cert.maskwrite32(0x1000, 0xFF, 42)
    ```
  }];
  let arguments = (ins UI32Attr:$address, UI32Attr:$mask, UI32Attr:$value);
  let assemblyFormat = [{
    `(` $address `,` $mask `,` $value `)` attr-dict
  }];
}

def AIE_CertMaskPoll32Op
    : AIEX_Op<"cert.maskpoll32", [HasParent<"CertJobOp">]> {
  let summary = "Wait until a masked 32-bit register matches a value";
  let description = [{
    Blocks the current job until `(read32(address) & mask) == value`.
    Lowers to the CERT ISA `MASK_POLL_32` instruction (opcode 0x14),
    with constant 32-bit operands in address, mask, value order.
    No timeout operand is encoded; polling behavior is controlled by firmware.

    Example:
    ```
      cert.maskpoll32(0x1D220, 0x1000000, 0)
    ```
  }];
  let arguments = (ins UI32Attr:$address, UI32Attr:$mask, UI32Attr:$value);
  let assemblyFormat = [{
    `(` $address `,` $mask `,` $value `)` attr-dict
  }];
}

def AIE_CertApplyOffset57Op
    : AIEX_Op<"cert.apply_offset_57", [HasParent<"CertJobOp">]> {
  let summary = "Apply offset 57 operation";
  let description = [{
    This operation adds a 57-bit offset to Shim DMA BD base address fields.
    The offset is the 64-bit argument at index `offset` in the current argument
    list.

    - `symbol`: a symbol pointing to the data to be patched.
    - `num_entries`: the number of Shim DMA BD entries to patch, at least 1.
      When there is more than one entry the sets of BDs must be contiguous.
      `cert-legalize-pages` rejects more than one entry.
    - `offset`: index into the argument list of the offset. 65535 instead
      patches relative to the base of the control code.

    Both are unsigned 16-bit fields of the encoded instruction, so they print
    as written (65535, not -1) and negative spellings are rejected.

    Example:
    ```
      memref.global "private" constant @bd_table : memref<9xi32> = dense<[0, -2147483648, 256, 117440512, 4351, 1, 1, 1, 1024]>
      ...
      cert.apply_offset_57(@bd_table, 1, 2)
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$symbol, UI16Attr:$num_entries,
      UI16Attr:$offset);
  let assemblyFormat = [{
    `(` $symbol `,` $num_entries `,` $offset `)` attr-dict
  }];
  let hasVerifier = 1;
}

def AIE_CertWaitTCTSOp : AIEX_Op<"cert.wait_tcts", [HasParent<"CertJobOp">]> {
  let summary = "Wait for a specified number of TCTs (Task Completion Tokens)";
  let description = [{
    Wait for `target_tcts` task completion tokens from a shim or memory tile
    DMA channel. The `channel_id` operand holds the ISA's `actor_id`, which
    the target model derives from the tile, DMA direction and channel number.

    Any job may enqueue tasks, but only one job at a time may wait on a given
    channel. Enable TCTs for the tasks and route them to the uC executing
    this wait. If too few tokens arrive, the job remains blocked indefinitely.
    Other runnable jobs can continue executing.

    Example:
    ```
      cert.wait_tcts(1, 2, 3) // Wait for 3 TCTs from actor 2 on tile 1
    ```
  }];
  let arguments = (ins I32Attr:$tile_id, I32Attr:$channel_id,
      I32Attr:$target_tcts);
  let assemblyFormat = [{
    `(` $tile_id `,` $channel_id `,` $target_tcts `)` attr-dict
  }];
}

def AIE_CertUcDmaWriteDesSyncOp
    : AIEX_Op<"cert.uc_dma_write_des_sync", [HasParent<"CertJobOp">]> {
  let summary = "uC DMA Write Descriptor Sync operation";
  let description = [{
    This operation enqueues a uC DMA transfer. The symbol operand refers to a
    cert.uc_dma_bd_chain operation.

    With `new_chain`, this enqueue starts a new chain: it is never merged into
    the enqueue before it, so the writes of the chains before it have landed
    when it starts.

    Example:
    ```
      cert.uc_dma_write_des_sync(@dma_descriptor)
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$symbol, UnitAttr:$new_chain);
  let assemblyFormat = [{
    `(` $symbol `)` attr-dict
  }];
}

def AIE_CertUcDmaWriteDesOp
    : AIEX_Op<"cert.uc_dma_write_des", [HasParent<"CertJobOp">]> {
  let summary = "uC DMA Write Descriptor operation";
  let description = [{
    Enqueues a uC DMA transfer without waiting for it, and stores a wait
    handle in register `wait_handle` for a later `cert.wait_uc_dma`. The
    symbol operand refers to a `cert.uc_dma_chain`.

    Example:
    ```
      cert.uc_dma_write_des(2, @dma_chain)
    ```
  }];
  let arguments = (ins AIEX_CertRegisterAttr:$wait_handle,
      FlatSymbolRefAttr:$symbol);
  let assemblyFormat = [{
    `(` $wait_handle `,` $symbol `)` attr-dict
  }];
}

def AIE_CertWaitUcDmaOp
    : AIEX_Op<"cert.wait_uc_dma", [HasParent<"CertJobOp">]> {
  let summary = "Wait for a uC DMA transfer to finish";
  let description = [{
    Waits for the transfer whose handle is in register `wait_handle`.

    The handle must be a job-local register r0..r7 whose reaching definition
    in the same job is a `cert.uc_dma_write_des`; `aie-cert-verify` checks
    this. The instruction also accepts a shared register r8..r23 carrying a
    handle across jobs, but this dialect does not.

    Example:
    ```
      cert.wait_uc_dma(2)
    ```
  }];
  let arguments = (ins AIEX_CertRegisterAttr:$wait_handle);
  let assemblyFormat = [{
    `(` $wait_handle `)` attr-dict
  }];
}

def AIE_CertLocalBarrierOp
    : AIEX_Op<"cert.local_barrier", [HasParent<"CertJobOp">]> {
  let summary = "Local barrier operation";
  let description = [{
    This operation represents a local barrier that synchronizes execution based on a barrier ID and the number of participants.
    The barrier is named as the assembler names it, `lb0`..`lb15`.

    Example:
    ```
      cert.local_barrier(lb1, 2)
    ```
  }];
  let arguments = (ins CertLocalBarrierId:$local_barrier_id,
      I32Attr:$num_participants);
  let assemblyFormat = [{
    `(` $local_barrier_id `,` $num_participants `)` attr-dict
  }];
}

def AIE_CertRemoteBarrierOp
    : AIEX_Op<"cert.remote_barrier", [HasParent<"CertJobOp">]> {
  let summary = "Remote barrier operation";
  let description = [{
    This operation represents a remote barrier that synchronizes execution
    based on a barrier ID `remote_barrier_id` and `party_mask`, a bit map of
    participant uC IDs. The barrier is named as the assembler names it,
    `rb0`..`rb6`, which AIEBU encodes as firmware ids 1..7.

    Example:
    ```
      cert.remote_barrier(rb1, 0x3)
    ```
  }];
  let arguments = (ins CertRemoteBarrierId:$remote_barrier_id,
      I32Attr:$party_mask);
  let assemblyFormat = [{
    `(` $remote_barrier_id `,` $party_mask `)` attr-dict
  }];
}

def AIE_CertRelAcqSyncOp
    : AIEX_Op<"cert.rel_acq_sync", [HasParent<"CertJobOp">]> {
  let summary = "Release-acquire global barrier on an AIE lock";
  let description = [{
    Releases the lock at rel_address, then busy-waits acquiring the lock at
    acq_address. Both addresses must refer to the same AIE lock; the
    release/acquire operation and its operand are encoded in the address bits.

    The acquire is a non-yielding busy-wait and never times out. No other job
    on the same microcontroller can progress while this operation waits, so the
    caller must avoid dependencies on work that microcontroller still owes.

    A symmetric N-participant barrier uses rel(+1) followed by acq_eq(N).
    Alternating that with rel(-1) followed by acq_eq(0) lets one lock serve
    repeated barriers without an explicit reset.

    Operand order is release then acquire, matching the aiebu assembler.

    Example (illustrative lock-request addresses):
    ```
      cert.rel_acq_sync(0x1000, 0x1004)
    ```
  }];
  let arguments = (ins UI32Attr:$rel_address, UI32Attr:$acq_address);
  let assemblyFormat = [{
    `(` $rel_address `,` $acq_address `)` attr-dict
  }];
}

def AIE_CertPreemptOp : AIEX_Op<"cert.preempt", [HasParent<"CertJobOp">]> {
  let summary = "Preemption point with save/restore control code references";
  let description = [{
    This operation defines a preemption point in control code. If preemption is
    required, the runtime will execute either the save or restore control code
    section depending on the context switch direction.

    - `id`: Preemption point index (must be consistent across all uCs in multi-uC case)
    - `save_section`: Symbol reference to control code section for saving state
    - `restore_section`: Symbol reference to control code section for restoring state

    This opcode should take one whole job which in turn should take one whole page.

    Example:
    ```
      cert.preempt(0, @save0, @restore0)
    ```
  }];
  let arguments = (ins I32Attr:$id, FlatSymbolRefAttr:$save_section,
      FlatSymbolRefAttr:$restore_section);
  let assemblyFormat = [{
    `(` $id `,` $save_section `,` $restore_section `)` attr-dict
  }];
}

def AIE_CertSaveTimestampsOp
    : AIEX_Op<"cert.save_timestamps", [HasParent<"CertJobOp">]> {
  let summary = "Record a timestamp tagged with an identifier";
  let description = [{
    Appends a record of the current timestamp, tagged with `unq_id`, to the
    microcontroller's debug record buffer, which the host can read back.

    Example:
    ```
      cert.save_timestamps(7)
    ```
  }];
  let arguments = (ins UI32Attr:$unq_id);
  let assemblyFormat = [{
    `(` $unq_id `)` attr-dict
  }];
}

def AIE_CertSaveRegisterOp
    : AIEX_Op<"cert.save_register", [HasParent<"CertJobOp">]> {
  let summary = "Record the value at an address tagged with an identifier";
  let description = [{
    Reads the 32-bit value at `address` and appends it, tagged with `unq_id`,
    to the microcontroller's debug record buffer, which the host can read
    back.

    Example:
    ```
      cert.save_register(0x1000, 9)
    ```
  }];
  let arguments = (ins UI32Attr:$address, UI32Attr:$unq_id);
  let assemblyFormat = [{
    `(` $address `,` $unq_id `)` attr-dict
  }];
}

def AIE_CertNopOp : AIEX_Op<"cert.nop", [HasParent<"CertJobOp">]> {
  let summary = "No operation (NOP)";
  let description = [{
    This operation represents a no-op instruction. It does nothing.

    Example:
    ```
      cert.nop
    ```
  }];
  let assemblyFormat = [{ attr-dict }];
}

def AIE_CertSectionOp
    : AIEX_Op<"cert.section", [HasParent<"AIE::DeviceOp">, AIESymbol,
                               SingleBlockImplicitTerminator<"AIE::EndOp">]> {
  let summary = "Named control code section";
  let description = [{
    This operation defines a named section of control code that can be referenced
    by other operations (like cert.load_pdi or cert.preempt). It corresponds to the
    assembly pattern of `label: ... .endl label`.

    The section contains one or more jobs and can be loaded/executed by referencing
    its symbol.

    Example:
    ```
      cert.section @pdi0 {
        cert.job(10) {
          cert.write32(0x6A3000, 0x2)
        }
      }

      cert.job(0) {
        cert.load_pdi(0, @pdi0)
      }
    ```
  }];
  let arguments = (ins SymbolNameAttr:$sym_name);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{
    $sym_name $body attr-dict
  }];
}

def AIE_CertLoadPdiOp : AIEX_Op<"cert.load_pdi", [HasParent<"CertJobOp">]> {
  let summary = "Load PDI (Platform Device Image)";
  let description = [{
    This operation loads a PDI (Platform Device Image), which is a piece of control code.
    It can be loaded by other control code at any time. The `symbol` operand refers to
    a cert.section containing the PDI jobs.

    The microcontroller skips a load whose `pdi_id` equals that of the PDI it
    loaded last, across every ELF on a hardware context, so equal ids must mean
    the same PDI across compilations. `aie-npu-to-cert` assigns provisional ids;
    `aie-cert-assign-pdi-ids` replaces them with content-derived ones. Ids 0 and
    0xFFFFFFFF are reserved: a uC can hold them as its last id after a reset or
    a restored preemption.

    This opcode should take one whole job which in turn should take one whole page.

    Example:
    ```
      cert.load_pdi(0, @pdi_section)
    ```
  }];
  let arguments = (ins UI32Attr:$pdi_id, FlatSymbolRefAttr:$symbol);
  let assemblyFormat = [{
    `(` $pdi_id `,` $symbol `)` attr-dict
  }];
}

def AIE_CertAttachToGroupOp
    : AIEX_Op<"cert.attach_to_group", [SingleBlockImplicitTerminator<
                                          "AIE::EndOp">]> {
  let summary = "Attach to a group operation";
  let description = [{
    This operation attaches enclosed jobs to a specified group identified by an
    integer ID.

    Example:
    ```
      cert.attach_to_group(1) {
        ...
        cert.job(2) {
          ...
        }
        cert.job(3) {
          ...
        }
        ...
      }
    ```
  }];
  let arguments = (ins I32Attr:$group_id);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $group_id `)` $body attr-dict }];
  let extraClassDeclaration = [{
    int getGroupID() { return getGroupId(); }
  }];
}

#endif // CERT_OPS
