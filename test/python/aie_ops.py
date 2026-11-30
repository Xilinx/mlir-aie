# Copyright (C) 2022 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
import numpy as np

# RUN: %PYTHON %s | FileCheck %s


from aie.dialects.aie import (
    Transport,
    AIEDevice,
    Core,
    Device,
    MemOp,
    ObjectFifoPort,
    buffer,
    external_buffer,
    bd_dim_layout,
    end,
    logical_tile,
    object_fifo,
    object_fifo_link,
    tile,
    cascade_flow,
    flow,
    WireBundle,
    packetflow,
    get_target_model,
    dma_bd,
)
from aie.dialects._aie_enum_gen import AIETileType
from aie.ir import InsertionPoint, Block
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
from util import construct_and_print_module


# CHECK-LABEL: tileOp
# CHECK: aie.tile(0, 0)
@construct_and_print_module
def tileOp():
    t = tile(col=0, row=0)


# CHECK-LABEL: tileOpControlPacket
# CHECK: aie.tile(1, 2) {controller_id = #aie.packet_info<pkt_type = 3, pkt_id = 4>}
@construct_and_print_module
def tileOpControlPacket():
    t = tile(col=1, row=2, packet_type=3, packet_id=4)


# CHECK-LABEL: logicalTileOpControlPacket
# CHECK: aie.logical_tile<CoreTile>(1, 2) {controller_id = #aie.packet_info<pkt_type = 3, pkt_id = 4>}
@construct_and_print_module
def logicalTileOpControlPacket():
    t = logical_tile(AIETileType.CoreTile, col=1, row=2, packet_type=3, packet_id=4)


# CHECK-LABEL: tileOpAllocationScheme
# CHECK: aie.tile(2, 2)
@construct_and_print_module
def tileOpAllocationScheme():
    t = tile(col=2, row=2)


# CHECK-LABEL: coreOp
# CHECK: %[[VAL1:.*]] = aie.tile(1, 1)
# CHECK: %[[VAL2:.*]] = aie.core(%[[VAL1]]) {
# CHECK:   aie.end
# CHECK: }
@construct_and_print_module
def coreOp():
    t = tile(col=1, row=1)
    c = Core(t)
    bb = Block.create_at_start(c.body)
    with InsertionPoint(bb):
        end()


# CHECK-LABEL: coreOpParameters
# CHECK: %[[VAL1:.*]] = aie.tile(1, 1)
# CHECK: %[[VAL2:.*]] = aie.core(%[[VAL1]]) {
# CHECK:   aie.end
# CHECK: } {dynamic_objfifo_lowering = false, stack_size = 2048 : i32}
@construct_and_print_module
def coreOpParameters():
    t = tile(col=1, row=1)
    c = Core(t, dynamic_objfifo_lowering=False, stack_size=2048)
    bb = Block.create_at_start(c.body)
    with InsertionPoint(bb):
        end()


# CHECK-LABEL: memOp
# CHECK: %[[VAL1:.*]] = aie.tile(2, 2)
# CHECK: %[[VAL2:.*]] = aie.mem(%[[VAL1]]) {
# CHECK:   aie.end
# CHECK: }
@construct_and_print_module
def memOp():
    t = tile(col=2, row=2)
    m = MemOp(T.index(), t)
    assert isinstance(m.result.owner.opview, MemOp)
    bb = Block.create_at_start(m.body)
    with InsertionPoint(bb):
        end()


# CHECK-LABEL: deviceOp
# CHECK: aie.device
@construct_and_print_module
def deviceOp():
    dev = Device(AIEDevice.xcvc1902)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        end()


# CHECK-LABEL: bufferOp
# CHECK: %[[VAL_0:.*]] = aie.tile(0, 3)
# CHECK: %[[VAL_1:.*]] = aie.buffer(%[[VAL_0]]) : memref<12xi32>
# CHECK: %[[VAL_2:.*]] = aie.buffer(%[[VAL_0]]) : memref<2x2xi32> = dense<{{\[}}[0, 1], [2, 3]]>
# CHECK: %[[VAL_3:.*]] = aie.buffer(%[[VAL_0]]) {address = 48879 : i32} : memref<42xi8>
@construct_and_print_module
def bufferOp():
    t = tile(col=0, row=3)
    b = buffer(t, np.ndarray[(12,), np.dtype[np.int32]])
    b = buffer(
        t,
        T.memref(2, 2, T.i32()),
        initial_value=np.arange(2 * 2, dtype=np.int32).reshape(2, 2),
    )
    b = buffer(t, np.ndarray[(42,), np.dtype[np.int8]], address=0xBEEF)


# CHECK-LABEL: externalBufferOp
# CHECK: %[[VAL_0:.*]] = aie.external_buffer : memref<12xi32>
# CHECK: %[[VAL_1:.*]] = aie.external_buffer {address = 209934011881080 : i64} : memref<13xi8>
@construct_and_print_module
def externalBufferOp():
    b = external_buffer(T.memref(12, T.i32()))
    c = external_buffer(T.memref(13, T.i8()), address=0xBEEF12345678)


# CHECK-LABEL: objFifo
# CHECK: %[[VAL0:.*]] = aie.tile(6, 6)
# CHECK: %[[VAL1:.*]] = aie.tile(2, 2)
# CHECK: aie.objectfifo @of0(%[[VAL0]] dimensionsToStream [<size = 1, stride = 2>], {%[[VAL1]] dimensionsFromStream [<size = 1, stride = 2>]}, 2 : i32) {transport = #aie.transport<dma>} : !aie.objectfifo<memref<4xf16>> = [dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00]> : memref<4xf16>, dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00]> : memref<4xf16>]
@construct_and_print_module
def objFifo():
    dev = Device(AIEDevice.xcvc1902)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        tile0 = tile(col=6, row=6)
        tile1 = tile(col=2, row=2)
        object_fifo(
            "of0",
            tile0,
            tile1,
            2,
            np.ndarray[(4,), np.dtype[np.float16]],
            [bd_dim_layout(size=1, stride=2)],
            [[bd_dim_layout(size=1, stride=2)]],
            transport=Transport.dma(),
            initValues=[np.arange(4, dtype=np.float16), np.arange(4, dtype=np.float16)],
        )
        end()


# CHECK-LABEL: objFifoLink
# CHECK: %[[VAL_0:.*]] = aie.tile(6, 3)
# CHECK: %[[VAL_1:.*]] = aie.tile(6, 1)
# CHECK: %[[VAL_2:.*]] = aie.tile(7, 3)
# CHECK: aie.objectfifo @[[VAL_3:.*]](%[[VAL_0]], {%[[VAL_1]]}, 2 : i32) : !aie.objectfifo<memref<12xf16>>
# CHECK: aie.objectfifo @[[VAL_4:.*]](%[[VAL_1]], {%[[VAL_2]]}, 2 : i32) : !aie.objectfifo<memref<12xf16>>
# CHECK: aie.objectfifo.link [@[[VAL_3]]] -> [@[[VAL_4]]]([] [])
@construct_and_print_module
def objFifoLink():
    dev = Device(AIEDevice.xcve2302)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        tile0 = tile(col=6, row=3)
        tile1 = tile(col=6, row=1)
        tile2 = tile(col=7, row=3)
        of0 = object_fifo("of0", tile0, tile1, 2, T.memref(12, T.f16()))
        of1 = object_fifo("of1", tile1, tile2, 2, T.memref(12, T.f16()))
        object_fifo_link(of0, of1, [], [])
        end()


# CHECK-LABEL: objFifoAcquire
# CHECK: %[[VAL_0:.*]] = aie.tile(6, 6)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 2)
# CHECK: aie.objectfifo @[[VAL_2:.*]](%[[VAL_0]], {%[[VAL_1]]}, 2 : i32) : !aie.objectfifo<memref<12xf16>>
# CHECK: %[[VAL_3:.*]] = aie.objectfifo.acquire @[[VAL_2]](Consume, 1) : memref<12xf16>
@construct_and_print_module
def objFifoAcquire():
    dev = Device(AIEDevice.xcvc1902)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        tile0 = tile(col=6, row=6)
        tile1 = tile(col=2, row=2)
        of0 = object_fifo("of0", tile0, tile1, 2, T.memref(12, T.f16()))
        C = Core(tile1)
        bb = Block.create_at_start(C.body)
        with InsertionPoint(bb):
            acq = of0.acquire(port=ObjectFifoPort.Consume, num_elem=1)
            end()
        end()


# CHECK-LABEL: objFifoSubviewAccess
# CHECK: %[[VAL_0:.*]] = aie.tile(6, 6)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 2)
# CHECK: aie.objectfifo @[[VAL_2:.*]](%[[VAL_0]], {%[[VAL_1]]}, 2 : i32) : !aie.objectfifo<memref<12xf16>>
# CHECK: %[[VAL_3:.*]] = aie.objectfifo.acquire @[[VAL_2]](Consume, 1) : memref<12xf16>
@construct_and_print_module
def objFifoSubviewAccess():
    dev = Device(AIEDevice.xcvc1902)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        tile0 = tile(col=6, row=6)
        tile1 = tile(col=2, row=2)
        of0 = object_fifo(
            "of0", tile0, tile1, 2, np.ndarray[(12,), np.dtype[np.float16]]
        )
        C = Core(tile1)
        bb = Block.create_at_start(C.body)
        with InsertionPoint(bb):
            acq = of0.acquire(ObjectFifoPort.Consume, 1)
            end()
        end()


# CHECK-LABEL: objFifoRelease
# CHECK: %[[VAL_0:.*]] = aie.tile(6, 6)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 2)
# CHECK: aie.objectfifo @[[VAL_2:.*]](%[[VAL_0]], {%[[VAL_1]]}, 2 : i32) : !aie.objectfifo<memref<12xf16>>
# CHECK: aie.objectfifo.release @[[VAL_2]](Produce, 1)
@construct_and_print_module
def objFifoRelease():
    dev = Device(AIEDevice.xcvc1902)
    bb = Block.create_at_start(dev.body_region)
    with InsertionPoint(bb):
        tile0 = tile(col=6, row=6)
        tile1 = tile(col=2, row=2)
        of0 = object_fifo("of0", tile0, tile1, 2, T.memref(12, T.f16()))
        C = Core(tile0)
        bb = Block.create_at_start(C.body)
        with InsertionPoint(bb):
            acq = of0.release(ObjectFifoPort.Produce, 1)
            end()
        end()


# CHECK-LABEL: cascadeFlowOp
# CHECK: %[[VAL_0:.*]] = aie.tile(1, 3)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 3)
# CHECK: aie.cascade_flow(%[[VAL_0]], %[[VAL_1]])
@construct_and_print_module
def cascadeFlowOp():
    t0 = tile(col=1, row=3)
    t1 = tile(col=2, row=3)
    cascade_flow(t0, t1)


# CHECK-LABEL: packetFlowOp
# CHECK: %[[VAL_0:.*]] = aie.tile(1, 3)
# CHECK: aie.packet_flow(16) {
# CHECK:   aie.packet_source<%[[VAL_0]], Core : 0>
# CHECK:   aie.packet_dest<%[[VAL_0]], Core : 0>
# CHECK: } {keep_pkt_header = true}
@construct_and_print_module
def packetFlowOp():
    t0 = tile(col=1, row=3)
    packetflow(
        pkt_id=0x10,
        source=t0,
        source_port=WireBundle.Core,
        source_channel=0,
        dests={"dest": t0, "port": WireBundle.Core, "channel": 0},
        keep_pkt_header=True,
    )


# CHECK-LABEL: packetMultiFlowOp
# CHECK: %[[VAL_0:.*]] = aie.tile(1, 3)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 4)
# CHECK: aie.packet_flow(16) {
# CHECK:   aie.packet_source<%[[VAL_0]], DMA : 0>
# CHECK:   aie.packet_dest<%[[VAL_0]], DMA : 1>
# CHECK:   aie.packet_dest<%[[VAL_1]], DMA : 1>
# CHECK: } {keep_pkt_header = true}
@construct_and_print_module
def packetMultiFlowOp():
    t0 = tile(col=1, row=3)
    t1 = tile(col=2, row=4)
    packetflow(
        pkt_id=0x10,
        source=t0,
        source_port=WireBundle.DMA,
        source_channel=0,
        dests=[
            {"dest": t0, "port": WireBundle.DMA, "channel": 1},
            {"dest": t1, "port": WireBundle.DMA, "channel": 1},
        ],
        keep_pkt_header=True,
    )


# CHECK-LABEL: packetPriorityFlowOp
# CHECK: %[[VAL_0:.*]] = aie.tile(1, 3)
# CHECK: %[[VAL_1:.*]] = aie.tile(2, 4)
# CHECK: aie.packet_flow(3) {
# CHECK:   aie.packet_source<%[[VAL_0]], DMA : 0>
# CHECK:   aie.packet_dest<%[[VAL_1]], DMA : 1>
# CHECK: } {priority_route = true}
@construct_and_print_module
def packetPriorityFlowOp():
    t0 = tile(col=1, row=3)
    t1 = tile(col=2, row=4)
    packetflow(
        pkt_id=3,
        source=t0,
        source_port=WireBundle.DMA,
        source_channel=0,
        dests={"dest": t1, "port": WireBundle.DMA, "channel": 1},
        priority_route=True,
    )


# CHECK-LABEL: flowViaOp
# CHECK: %[[SRC:.*]] = aie.tile(1, 3)
# CHECK: %[[VIA:.*]] = aie.tile(1, 4)
# CHECK: %[[DST:.*]] = aie.tile(1, 5)
# CHECK: aie.flow(%[[SRC]], DMA : 0, %[[DST]], DMA : 1) via (%[[VIA]] : South : 2 -> North : 3)
@construct_and_print_module
def flowViaOp():
    src = tile(col=1, row=3)
    via = tile(col=1, row=4)
    dst = tile(col=1, row=5)
    flow(
        src,
        WireBundle.DMA,
        0,
        dst,
        WireBundle.DMA,
        1,
        vias=[(via, WireBundle.South, 2, WireBundle.North, 3)],
    )


# CHECK-LABEL: packetFlowViaOp
# CHECK: %[[SRC:.*]] = aie.tile(1, 3)
# CHECK: %[[VIA:.*]] = aie.tile(1, 4)
# CHECK: %[[DST:.*]] = aie.tile(1, 5)
# CHECK: aie.packet_flow(3) {
# CHECK:   aie.packet_source<%[[SRC]], DMA : 0>
# CHECK:   aie.packet_dest<%[[DST]], DMA : 1>
# CHECK: } via (%[[VIA]] : South : 2 -> North : 3)
@construct_and_print_module
def packetFlowViaOp():
    src = tile(col=1, row=3)
    via = tile(col=1, row=4)
    dst = tile(col=1, row=5)
    packetflow(
        pkt_id=3,
        source=src,
        source_port=WireBundle.DMA,
        source_channel=0,
        dests={"dest": dst, "port": WireBundle.DMA, "channel": 1},
        vias=[(via, WireBundle.South, 2, WireBundle.North, 3)],
    )


# CHECK-LABEL: dmaBDOp
# CHECK: %[[VAL_0:.*]] = aie.tile(1, 3)
# CHECK: %[[VAL_1:.*]] = aie.buffer(%[[VAL_0]]) : memref<12xi32>
# CHECK: aie.dma_bd(%[[VAL_1]] : memref<12xi32>) {packet = #aie.packet_info<pkt_id = 4>}
@construct_and_print_module
def dmaBDOp():
    t0 = tile(col=1, row=3)
    b = buffer(t0, np.ndarray[(12,), np.dtype[np.int32]])
    dma_bd(b, packet=(0, 4))


# CHECK-LABEL: test_module_context
# CHECK: module {
# CHECK:   %tile_1_1 = aie.tile(1, 1)
# CHECK:   %core_1_1 = aie.core(%tile_1_1) {
# CHECK:     aie.end
# CHECK:   }
# CHECK: }
def test_module_context():
    print("test_module_context")

    with mlir_mod_ctx() as ctx:
        t = tile(col=1, row=1)
        c = Core(t)
        bb = Block.create_at_start(c.body)
        with InsertionPoint(bb):
            end()

    print(ctx.module)


test_module_context()


# CHECK-LABEL: test_target_model
# CHECK: xcvc1902 rows 9
# CHECK: xcvc1902 cols 50
# CHECK: xcvc1902 npu False
# CHECK: npu1 rows 6
# CHECK: npu1 cols 4
# CHECK: npu1 npu True
# CHECK: npu1_1col rows 6
# CHECK: npu1_1col cols 1
# CHECK: npu1_1col npu True
def test_target_model():
    print("test_target_model")
    for d in AIEDevice:
        tm = get_target_model(d)
        print(f"{d} rows {tm.rows()}")
        print(f"{d} cols {tm.columns()}")
        print(f"{d} npu {tm.is_npu()}")


test_target_model()


# CHECK-LABEL: test_target_model_reset_keeps_data_memory
# CHECK: npu1 False
# CHECK: npu2 True
# CHECK: npu2_1col True
def test_target_model_reset_keeps_data_memory():
    print("test_target_model_reset_keeps_data_memory")
    for d in [AIEDevice.npu1, AIEDevice.npu2, AIEDevice.npu2_1col]:
        print(f"{d} {get_target_model(d).reset_keeps_data_memory()}")


test_target_model_reset_keeps_data_memory()


# CHECK-LABEL: test_target_model_dma_bd_bits
# CHECK: npu1 (0, 0) wrap 10 step 20 iter 6
# CHECK: npu1 (0, 1) wrap 10 step 17 iter 6
# CHECK: npu1 (0, 2) wrap 8 step 13 iter 6
# CHECK: npu1 granularity 32
def test_target_model_dma_bd_bits():
    print("test_target_model_dma_bd_bits")
    d = AIEDevice.npu1
    tm = get_target_model(d)
    # (0, 0) ShimNOC, (0, 1) MemTile, (0, 2) Core: one of each tile type.
    for col, row in [(0, 0), (0, 1), (0, 2)]:
        wrap = tm.get_dma_bd_wrap_bits(col, row)
        step = tm.get_dma_bd_step_bits(col, row)
        it = tm.get_dma_bd_iter_bits(col, row)
        print(f"{d} ({col}, {row}) wrap {wrap} step {step} iter {it}")
    print(f"{d} granularity {tm.get_address_gen_granularity()}")


test_target_model_dma_bd_bits()


# CHECK-LABEL: test_target_model_dma_limits
# CHECK: xcvc1902 lock max 1 repeat max 0 queue depth 0
# CHECK: npu1 lock max 63 repeat max 255 queue depth 4
# CHECK: npu2 lock max 63 repeat max 255 queue depth 4
def test_target_model_dma_limits():
    print("test_target_model_dma_limits")
    for d in [AIEDevice.xcvc1902, AIEDevice.npu1, AIEDevice.npu2]:
        tm = get_target_model(d)
        print(
            f"{d} lock max {tm.get_max_lock_value()} "
            f"repeat max {tm.get_max_repeat_count()} "
            f"queue depth {tm.get_dma_task_queue_depth()}"
        )


test_target_model_dma_limits()


# CHECK-LABEL: test_target_model_program_memory
# CHECK: npu1 program memory 0x20000 size 0x4000
# CHECK: npu2 program memory 0x20000 size 0x4000
def test_target_model_program_memory():
    print("test_target_model_program_memory")
    for d in [AIEDevice.npu1, AIEDevice.npu2]:
        tm = get_target_model(d)
        print(
            f"{d} program memory {tm.get_program_memory_address():#x} "
            f"size {tm.get_program_memory_size():#x}"
        )


test_target_model_program_memory()


# A mem tile's channels each submit their own half of its 48 BD ids; a compute
# tile's buffer a full-width vector access reads is aligned to its vector width.
# CHECK-LABEL: test_target_model_bd_ranges_and_vector_alignment
# CHECK: npu2 memtile channel 0 (0, 24)
# CHECK: npu2 memtile channel 1 (24, 48)
# CHECK: is not a tile of this device
# CHECK: is not a tile of this device
# CHECK: tile (0, 1) has no DMA channel 6
# CHECK: tile (0, 2) has no DMA channel 2
# CHECK: tile (0, 2) has no DMA channel -1
# CHECK: tile (0, 0) has no DMA channel 0
# CHECK: tile (1, 0) has no DMA channel 0
# CHECK: xcvc1902 shim NOC tile (2, 0) channel 0 (0, 16)
# CHECK: npu1 vector alignment 256 bits
# CHECK: npu2 vector alignment 512 bits
def test_target_model_bd_ranges_and_vector_alignment():
    print("test_target_model_bd_ranges_and_vector_alignment")
    tm = get_target_model(AIEDevice.npu2)
    for channel in (0, 1):
        print(
            f"npu2 memtile channel {channel} "
            f"{tm.get_bd_id_range_for_channel(0, 1, channel)}"
        )
    bad = [(tm.columns(), 0, 0), (0, tm.rows(), 0), (0, 1, 6), (0, 2, 2), (0, 2, -1)]
    for col, row, channel in bad:
        try:
            tm.get_bd_id_range_for_channel(col, row, channel)
        except ValueError as e:
            print(e)
    # xcvc1902's shim PL tiles have no DMA.
    vc1902 = get_target_model(AIEDevice.xcvc1902)
    for col in (0, 1):
        try:
            vc1902.get_bd_id_range_for_channel(col, 0, 0)
        except ValueError as e:
            print(e)
    print(
        "xcvc1902 shim NOC tile (2, 0) channel 0 "
        f"{vc1902.get_bd_id_range_for_channel(2, 0, 0)}"
    )
    for d in [AIEDevice.npu1, AIEDevice.npu2]:
        tm = get_target_model(d)
        print(
            f"{d} vector alignment {tm.get_compute_tile_max_vector_align_bits()} bits"
        )


test_target_model_bd_ranges_and_vector_alignment()


# CHECK-LABEL: test_target_model_shim_burst_lengths
# CHECK: xcvc1902 [64, 128, 256]
# CHECK: npu1 [64, 128, 256]
# CHECK: npu2 [64, 128, 256, 512]
def test_target_model_shim_burst_lengths():
    print("test_target_model_shim_burst_lengths")
    for d in [AIEDevice.xcvc1902, AIEDevice.npu1, AIEDevice.npu2]:
        print(f"{d} {get_target_model(d).get_shim_burst_lengths()}")


test_target_model_shim_burst_lengths()
