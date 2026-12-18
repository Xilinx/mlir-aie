<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# AIE4 configuration delivery

How the compiler delivers the configuration of an AIE4 (npu3) device in CERT
control code, and what each dispatch must guarantee for that to work. AIE2,
AIE2P and AIE2PS output is unchanged by everything described here.

## Microcontroller behaviour the rules depend on

The rules below follow from how the AIE4 microcontroller runs control code.
They are stated as behaviour, observed on hardware and in the assembler; the
compiler cannot check them.

- `LOAD_PDI` skips the load when its PDI id equals the id of the PDI that
  microcontroller loaded last. The last id is kept across every ELF dispatched
  on a hardware context, so equal ids must mean equal configuration across
  separately compiled ELFs. Only an immediate repeat is skipped: A, B, A
  reloads A. After a reset of the microcontroller, the first `LOAD_PDI` always
  loads.
- `LOAD_PDI` does not reset the array. On AIE2P, loading a PDI resets the
  array first; on AIE4 a configuration lands on whatever the previous
  configuration or dispatch left running unless something resets it.
- Restoring a preempted command brings memtile data memory back from DDR and
  then replays the section the microcontroller loaded last.
- The assembler (aiebu) accepts one `LOAD_PDI` per label in a column, and one
  section file per name.

## The reset

Because a load does not reset the array, every AIE4 configuration starts with a
reset of the partition. It visits every tile of the partition, not only the
device's, since a previous design may have left state on tiles this one does
not use, in this order:

1. Hold every core in reset, enable cleared.
2. Read back each `Core_Control`, so the core resets land before any channel
   reset.
3. Zero every stream switch configuration register (data and 32-bit switches:
   port configuration, deterministic merge) of every NoC shim, memtile and core
   tile; packet slots are cleared only where the configuration that follows has
   packet rules (elsewhere no port is left in packet mode, so a stale slot is
   inert).
4. Assert, then release, the reset of every core-tile and memtile DMA channel,
   writing each channel's default mode.
5. Clear every memtile MM2S constant pad value.
6. Return the shim data channels to their default modes (they have no reset
   field).
7. Release the cores' reset, leaving them disabled; the configuration enables
   the cores it loads.

Registers and channel counts come from the AIE4 register database; the
writes come from aie-codegen (`AIERTControl::addPartitionReset`). Every write
is a plain write of a known value (`Core_Control` and each channel's control
register are written whole), so in CERT the writes are uC-DMA chains; only the
`Core_Control` readbacks are register polls.

The configuration that follows also zeroes every declared memtile lock without
an initializer (tiles with a core already zero all their locks), so a lock does
not keep the count the previous dispatch left.

`aie-npu-to-cert` also uses uC-DMA chains for generated configuration sections
and configurations it inlines after `aiex.npu.write_reset`. All columns stay
on the issuing uC. The pass introduces no worker uCs or remote barriers.

The pass combines consecutive plain writes to adjacent words on the same tile
into a single block write. It folds a masked write into a full write only
for `Core_Control`, `DMA_S2MM_<n>_Ctrl` and `DMA_MM2S_<n>_Ctrl`, where `<n>`
is a data channel number. Dedicated trace and control-packet DMA channels
are excluded even when their previous values are known.

Earlier writes must establish the entire word. The pass tracks values from
the start of the immediately preceding partition reset, if present, which
writes these registers in full. Folding assumes that bits outside the mask
retain their values and can be written back without side effects. For example,
when enabling a core, the full write preserves the cleared `Reset` bit.
The register database lacks field access types, so the pass restricts folding
by register name. A remaining `MASK_WRITE_32` ends the chain.

The first queue push and the first core enable each start a new chain.
This lets writes to locks, buffers and routes complete before a DMA or core
can use them. The page legalizer preserves these boundaries when it merges
adjacent enqueues.

To keep individual `WRITE_32` and `MASK_WRITE_32` instructions for debugging,
use `aiecc --no-config-uc-dma` or `aie-npu-to-cert{config-uc-dma=false}`.
The partition reset still uses uC DMA. The optimization leaves teardown,
hand-written `configure` sequences, configurations already inlined by
`aie-expand-load-pdi` with `inline-config=true`, control packets and transaction
binaries unchanged.

Not reset:

- memtile and core data memory. Buffers with initializers are written again;
  everything else keeps its contents;
- BDs the configuration does not write;
- memtile locks the design does not declare, and shim locks;
- trace, event and performance-counter state;
- data already in stream switch FIFOs.

The reset reaches the array in two ways:

- `aiex.npu.write_reset` writes it in line (see `--aie-expand-load-pdi`
  below);
- `aie-npu-to-cert` puts it at the top of every configuration that
  `convert-aie-to-transaction` generated (the sequence tagged
  `aie.generated_configure`). Hand-written configuration is left as written.

## Loaded configuration

`aie-npu-to-cert` turns each device a program loads (`aiex.configure`,
`aiex.npu.load_pdi`) into a `cert.section` that a `cert.load_pdi` names. On
AIE4 the entry device's own configuration is delivered the same way:

```
job 1:      LOAD_PDI <id>, @main      ; {cert.configure}, first on uC 0
sequences:  the runtime sequences; a load of @dev becomes LOAD_PDI <id>, @dev
section @main:  reset, then the entry's configuration
section @dev:   reset, then @dev's configuration
```

- The entry's generated configuration becomes a section named after the
  entry, and job 1 only loads it. An `aiex.npu.load_pdi` of the entry heading
  its first runtime sequence is that same load and is dropped.
- A repeated dispatch skips the load, and so the reset and the configuration.
  A dispatch that does load (the first on a hardware context, a load of
  another configuration, another ELF on the same context) runs the reset and
  then the configuration.
- A program on more than one microcontroller keeps its configuration as job
  1, which runs on every dispatch: a `LOAD_PDI` on uC 0 alone would leave the
  others out of step at the barrier that follows a load.

On other targets the entry's configuration stays job 1.

### Pure dispatchers

A device whose program configures other devices (`aiex.configure`,
`aiex.npu.load_pdi` or `cert.load_pdi` of another device, or
`aiex.npu.write_config`) and that configures nothing beyond its own stream
switch routing is a pure dispatcher. `convert-aie-to-transaction` gives it no
configuration: the devices it configures set up their own routes after their
reset. It has no section and no reset, and the first load of a device it
dispatches leads its program, where a repeated dispatch skips it like any
other.

An AIE4 entry that configures resources of its own and also configures other
devices is an error: the other devices' configuration starts with a reset of
the partition, which would undo the entry's resources. Move them into a device
the entry configures.

### PDI ids and load sites

`aie-npu-to-cert` numbers sections 1, 2, ... per module, which is not enough
when the last loaded id is kept across ELFs: two separately compiled ELFs
would both use id 1, and the second would run on the first one's
configuration. After `cert-legalize-pages` has fixed the section contents:

- `aie-cert-per-site-sections` gives each `cert.load_pdi` site its own copy
  of the section it loads (`<device>__site<n>`), so that each site has its own
  label and section file for the assembler. The copies are cloned from one
  template whose job ids are renumbered per page, so they are identical;
- `aie-cert-assign-pdi-ids` then replaces every id with a 32-bit fold of a
  hash of the loaded section's content. Sections with equal content share an
  id whatever device or name they came from, and different sections get
  different ids. Two different sections loaded on one microcontroller that
  fold to the same id are an error; a collision between two separately
  compiled ELFs cannot be checked (about n^2 / 2^33 for n configurations).

A program that loads A, then B, then A loads all three on its first dispatch.
On a repeated dispatch on the same hardware context the first load of A is
skipped (A is what the previous dispatch ended with), and B and A reload.

## Contract

A repeated dispatch is correct only if the previous dispatch left the array in
the post-configuration state of the section loaded last. This is the AIE2
contract too: the AIE2 firmware also skips a reload of the same PDI. A design
dispatched more than once on one hardware context must meet all of:

- cores loop forever;
- cyclic DMA chains are balanced, so they end each dispatch where they
  started;
- bounded tasks are pushed again by the sequence on every dispatch;
- outgoing streams are drained and shim tasks have completed before every
  configuration change: at the end of a dispatch, and before every load of
  another device inside a program. The stream switch clear does not remove
  data already in switch FIFOs.

The compiler does not check these conditions. A design dispatched once per
hardware context needs none of this. Designs whose cores finish, or with
other state a repeat must rebuild, can use `--aie-expand-load-pdi`.

## `--aie-expand-load-pdi`

The expansion writes each configuration in line (`aiex.npu.write_config`) on
every dispatch instead of loading it. On AIE2P it loads an empty device ahead
of each configuration, so that the firmware resets the array, alternating
between two empty devices so that no load is skipped. On AIE4 a load does not
reset the array, so the reset is an `aiex.npu.write_reset` before each
configuration instead: no empty device, no alternation and no trailing load.
On AIE4 an `aiex.npu.write_config` must follow an `aiex.npu.write_reset`, or an
`aiex.npu.write_teardown` standing in for it. Elsewhere the pass lowers each
`write_reset` it places to the empty-device load, so other targets' output is
unchanged.

Expanding to control packets (`--load-pdi-to-ctrl-pkt`) writes the reset and the
column-control overlay in line, as CERT writes and uC-DMA chains, then sends
the configuration as control packets from each shim's ControlMM2S DMA.

The expansion marks the runtime sequence with `aiex.batch_control_packets`.
Up to 128 consecutive eligible writes on the same unicast or multicast
route share a transfer. Eligible writes include core data and program
memory. During setup, before DMA activation and core enable, configuration
generation also marks single-word core-tile lock values and data-switch
port settings with `aiex.batch_setup_write`. They retain their original
order, including repeated writes to the same lock. The switch strips the one
routing header at the start of the transfer. Each write keeps its own
control word and payload of up to 16 words. An extra routing header would
be decoded as a control word and could cause an unintended write. Reads,
writes requesting a response, unmarked register writes and writes to other tile
kinds get separate transfers. Every intervening operation, including a
compiler-only barrier, ends the batch. Standalone sequences without the
attribute retain one routing header and transfer per control packet.

A configuration written in line, or sent as control packets, cannot be combined
with a `cert.preempt` (restore replays the section loaded last, not
configuration written in line), nor with a program on more than one
microcontroller (uC 0 would reset columns the other microcontrollers may be
using, with nothing ordering them).

### Control-packet reloads

A single microcontroller can run a sequence of configurations with different
tile footprints, programs, DMA settings and initialized buffers. Each expanded
load writes the partition reset and reinstalls the shared overlay, even when
reloading the same program. Before each reload, finish outstanding transfers,
consume completion tokens and drain streams. The reset leaves data in switch
FIFOs and does not clear uninitialized memory.

The overlay delivers configuration packets to each tile by its column and
controller ID. An explicit ID for a tile applies to every configuration that
uses it. IDs must be unique within a column and may repeat across columns.
The overlay needs one common ControlMM2S channel per covered column throughout
the reload. Its completion tokens return to Controller32 port 0 on shim (0, 0)
before the application's routes are available.

The overlay can replace an application token flow from a port it owns if the
flow goes to that controller alone, matches only the tile's ID and retains
the packet header. An omitted header setting retains the header at Controller32.
An explicit waypoint or a broader mask prevents replacement. The overlay
routes first regardless of the application's routing priority hint.

## Preemption

On restore the microcontroller brings memtile data back from DDR, then
replays the whole section it loaded last, reset included, then resumes after
the `PREEMPT` job. `aie-cert-verify` checks, on AIE4:

1. a loaded section in a design with `cert.preempt` writes no memtile data
   memory (buffer initializers): the replay would overwrite the restored data;
2. every `cert.preempt` has an earlier `cert.load_pdi` on its microcontroller:
   without one the replay would use an unset or stale section.

`aie-expand-load-pdi` rejects a `cert.preempt` with configuration written in
line, as above. Preempt points must sit at post-configuration state; that is
not checked.

## Known gaps

- Multi-microcontroller programs keep their configuration as job 1 (no
  matching per-microcontroller loads yet), and `aie-cert-per-site-sections`
  refuses them.
- The contract above is not checked: cores that finish, unbalanced DMA chains
  and undrained streams go undiagnosed.
- 32-bit PDI ids: a hash collision between two ELFs on one hardware context
  would skip a load that should run.
- Per-site section copies grow the ELF with each extra load site of a device.
- Trace, event and performance-counter state survive a reload.
