#!/usr/bin/env python3
#
# Copyright (C) 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""AIE Register Database Utilities.

Provides the AIEAddressDecoder class for decoding AIE array addresses,
and MLIRModuleAnnotator for annotating MLIR files with register information.

Usage:
    from aie.utils.regdb import AIEAddressDecoder

    decoder = AIEAddressDecoder()
    info = decoder.parse_address(0x1D200)

CLI Usage:
    # Decode an address
    python -m aie.utils.regdb 0x100010

    # Decode an AIE4 (npu3) address
    python -m aie.utils.regdb --arch aie4 0x6A0110

    # Annotate an MLIR file
    python -m aie.utils.regdb -a input.mlir -o output.mlir
    python -m aie.utils.regdb -a input.mlir --in-place
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

from aie.utils.config import root_path

logger = logging.getLogger(__name__)


class AIEAddressDecoder:
    """Decoder for AIE array addresses."""

    # Memory region definitions per architecture: (name, base_offset, size_bytes)
    # These are regions where addresses within the range should show offset from base
    MEMORY_REGIONS = {
        "aie2": {
            "core": [
                ("Program_Memory", 0x20000, 0x4000),  # 16KB program memory
                ("DataMemory", 0x0, 0x10000),  # 64KB data memory
            ],
            "memory": [
                ("DataMemory", 0x0, 0x10000),  # 64KB data memory for memory module
            ],
            "memory_tile": [
                ("DataMemory", 0x0, 0x80000),  # 512KB data memory for memtile
            ],
        },
        "aie4": {
            "core": [
                ("Program_Memory", 0x80000, 0x8000),  # 32KB program memory
                ("DataMemory", 0x0, 0x20000),  # 128KB data memory
            ],
            "memory": [
                ("DataMemory", 0x0, 0x20000),  # 128KB data memory for memory module
            ],
            "memory_tile": [
                # 4MB data memory, above the memtile's 1MB register space
                ("DataMemory", 0x100000, 0x400000),
            ],
        },
    }

    # Arch -> (register database file, AIEDevice for the target model)
    ARCHES = {
        "aie2": ("aie_registers_aie2.json", "npu1"),
        "aie4": ("aie_registers_aie4.json", "npu3"),
    }

    def __init__(self, arch: str = "aie2"):
        """Initialize decoder with register database.

        Args:
            arch: Architecture name, one of ARCHES ("aie2" or "aie4")
        """
        if arch not in self.ARCHES:
            raise ValueError(
                f"Unknown architecture '{arch}', expected one of {sorted(self.ARCHES)}"
            )
        self.arch = arch
        self.database: dict = {}
        self.load_database()

    def get_target_model(self):
        """Return the target model of this architecture's reference device."""
        import aie.dialects.aie as aiedialect

        AIEDevice = getattr(aiedialect, "AIEDevice")
        device = getattr(AIEDevice, self.ARCHES[self.arch][1])
        return aiedialect.get_target_model(device)

    def load_database(self):
        """Load the register database from JSON file."""
        db_file = self.ARCHES[self.arch][0]
        db_path = Path(root_path()) / "lib" / "regdb" / db_file

        try:
            with open(db_path, "r") as f:
                self.database = json.load(f)
        except FileNotFoundError:
            logger.error("Database file '%s' not found.", db_path)
            logger.error(
                "Please run the appropriate parser script to generate the database."
            )
            raise
        except json.JSONDecodeError as e:
            logger.error("Invalid JSON in database file: %s", e)
            raise

    def parse_address(self, address: int) -> Optional[Dict]:
        """Parse an AIE address and return decoded information.

        Args:
            address: Address to decode (hex or decimal)

        Address format: target_model.get_tile_address(col, row) + offset

        Where:
        - col: column number
        - row: row number; the target model maps addresses to rows (an AIE4
          memtile spans several 1MB address rows)
          - row 0: shim tile (shim module)
          - row 1: memtile (memory_tile module)
          - row 2+: core tile (core, memory modules)
        """
        target_model = self.get_target_model()

        # Extract col, row, and offset using target model
        col = target_model.get_column_from_address(address)
        row = target_model.get_row_from_address(address)
        register_offset = address - target_model.get_tile_address(col, row)

        # Determine tile type and candidate modules
        if target_model.is_mem_tile(col, row):
            tile_type = "memory_tile"
            module_candidates = ["memory_tile"]
        elif target_model.is_core_tile(col, row):
            tile_type = "core_tile"
            module_candidates = ["core", "memory"]
        else:
            tile_type = "shim_tile"
            module_candidates = ["shim"]

        # Look for a match in the candidate modules
        for module_name in module_candidates:
            module_data = self.database.get("modules", {}).get(module_name, {})
            register_info = self.find_register_by_offset(module_data, register_offset)

            if register_info:
                result = {
                    "address": hex(address),
                    "col": col,
                    "row": row,
                    "tile_type": tile_type,
                    "module": module_name,
                    "register": register_info["name"],
                    "offset": register_info["offset"],
                    "width": register_info.get("width", "unknown"),
                    "type": register_info.get("type", "unknown"),
                    "description": register_info.get("description", ""),
                    "reset_value": register_info.get("reset", "unknown"),
                }

                # Include bit-fields if available
                if "bit_fields" in register_info:
                    result["bit_fields"] = register_info["bit_fields"]

                return result

        # If no exact match found, check for memory regions
        for module_name in module_candidates:
            memory_region = self.find_memory_region(module_name, register_offset)
            if memory_region:
                return {
                    "address": hex(address),
                    "col": col,
                    "row": row,
                    "tile_type": tile_type,
                    "module": module_name,
                    "register": f"{memory_region['name']}+0x{memory_region['region_offset']:X}",
                    "offset": hex(register_offset),
                    "description": memory_region["description"],
                    "is_memory_region": True,
                    "memory_region_name": memory_region["name"],
                    "memory_region_offset": memory_region["region_offset"],
                }

        # If no match found, return basic info
        return {
            "address": hex(address),
            "col": col,
            "row": row,
            "tile_type": tile_type,
            "module": "unknown",
            "register": "unknown",
            "offset": hex(register_offset),
            "description": "Address not found in database",
        }

    def find_register_by_offset(self, module_data: Dict, offset: int) -> Optional[Dict]:
        """Find a register in a module by its offset."""
        registers = module_data.get("registers", [])

        for register in registers:
            reg_offset_str = register.get("offset", "")

            # Parse offset (handle formats like "0x0000032000")
            try:
                if reg_offset_str.startswith("0x"):
                    reg_offset = int(reg_offset_str, 16)
                else:
                    reg_offset = int(reg_offset_str)

                if reg_offset == offset:
                    return register
            except (ValueError, AttributeError):
                continue

        return None

    def find_memory_region(self, module_name: str, offset: int) -> Optional[Dict]:
        """Check if an offset falls within a known memory region.

        Args:
            module_name: The module name (core, memory, memory_tile, etc.)
            offset: The register offset within the tile

        Returns:
            Dict with memory region info if found, None otherwise
        """
        # Check for memory regions in this module
        regions = self.MEMORY_REGIONS[self.arch].get(module_name, [])

        for region_name, base_offset, size_bytes in regions:
            if base_offset <= offset < base_offset + size_bytes:
                # Calculate offset within the memory region
                region_offset = offset - base_offset
                return {
                    "name": region_name,
                    "base_offset": base_offset,
                    "region_offset": region_offset,
                    "size_bytes": size_bytes,
                    "description": f"{region_name} region ({size_bytes // 1024}KB)",
                }

        return None

    def encode_address(
        self,
        col: int,
        row: int,
        register_name: str,
        module_name: Optional[str] = None,
    ) -> Optional[int]:
        """Encode col, row, and register name into an address (reverse lookup).

        Address format: target_model.get_tile_address(col, row) + offset

        Args:
            col: Column number
            row: Row number
            register_name: Name of the register (case-insensitive)
            module_name: Optional module name to search in
        """
        target_model = self.get_target_model()

        # Find the register
        register_info = None
        register_offset = None

        # Determine which modules to search based on tile type (if no module specified)
        if module_name:
            modules_to_search = [module_name]
        else:
            # Determine tile type and prioritize appropriate modules
            if target_model.is_mem_tile(col, row):
                # Memory tile: only search memory_tile module
                modules_to_search = ["memory_tile"]
            elif target_model.is_core_tile(col, row):
                # Core tile: search core and memory modules (core first)
                modules_to_search = ["core", "memory"]
            else:
                # Shim tile: search shim module
                modules_to_search = ["shim"]

        for mod_name in modules_to_search:
            module_data = self.database["modules"].get(mod_name, {})
            for register in module_data.get("registers", []):
                if register.get("name", "").lower() == register_name.lower():
                    register_info = register
                    break
            if register_info:
                break

        if not register_info:
            return None

        # Parse register offset
        offset_str = register_info.get("offset", "")
        try:
            if offset_str.startswith("0x"):
                register_offset = int(offset_str, 16)
            else:
                register_offset = int(offset_str)
        except (ValueError, AttributeError):
            return None

        # Calculate address using target model
        address = target_model.get_tile_address(col, row) + register_offset

        return address

    def format_result(
        self,
        result: Optional[Dict],
        include_delimiters: bool = False,
        show_bit_fields: bool = False,
    ) -> str:
        """Format decoded result for display.

        Args:
            result: Decoded address information
            include_delimiters: If True, include `=` and `-` separator lines
            show_bit_fields: If True, include bit field definitions
        """
        if not result:
            return "Unable to decode address"

        lines = []

        if include_delimiters:
            lines.append("=" * 70)

        lines.extend(
            [
                f"Address:     {result['address']}",
            ]
        )

        if include_delimiters:
            lines.append("-" * 70)

        lines.extend(
            [
                f"Column:      {result['col']}",
                f"Row:         {result['row']}",
                f"Tile Type:   {result['tile_type']}",
                f"Module:      {result['module']}",
                f"Register:    {result['register']}",
                f"Offset:      {result['offset']}",
            ]
        )

        if "width" in result:
            lines.append(f"Width:       {result['width']} bits")
        if "type" in result:
            lines.append(f"Access Type: {result['type']}")
        if "reset_value" in result:
            lines.append(f"Reset Value: {result['reset_value']}")

        if include_delimiters:
            lines.append("-" * 70)

        if "description" in result and result["description"]:
            lines.append(f"Description: {result['description']}")

        if show_bit_fields and "bit_fields" in result and result["bit_fields"]:
            if include_delimiters:
                lines.append("-" * 70)
            lines.append("Bit Fields:")
            for field in result["bit_fields"]:
                field_name = field.get("name", "")
                bits = field.get("bits", "")
                field_type = field.get("type", "")
                field_reset = field.get("reset", "")
                field_desc = field.get("description", "")

                field_line = f"  [{bits}] {field_name}"
                if field_type:
                    field_line += f" ({field_type})"
                if field_reset:
                    field_line += f" reset={field_reset}"
                lines.append(field_line)
                if field_desc:
                    lines.append(f"      {field_desc}")

        if include_delimiters:
            lines.append("=" * 70)

        return "\n".join(lines)


class MLIRModuleAnnotator:
    """Annotates MLIR modules with register information using Python bindings."""

    def __init__(self, arch: str = "aie2"):
        """Initialize with AIE decoder.

        Args:
            arch: Architecture name ("aie2" or "aie4"). annotate_module
                switches to the architecture of the module's device.
        """
        self.decoder = AIEAddressDecoder(arch=arch)

    def decode_bit_field_value(self, value: int, bit_range: str) -> int:
        """Extract bits from value based on bit range.

        Args:
            value: The value to extract from
            bit_range: Bit range like "31:24" or "0"

        Returns:
            Extracted field value
        """
        if ":" in bit_range:
            # Range like "31:24"
            parts = bit_range.split(":")
            high = int(parts[0])
            low = int(parts[1])
            mask = (1 << (high - low + 1)) - 1
            field_value = (value >> low) & mask
        else:
            # Single bit like "0"
            bit = int(bit_range)
            field_value = (value >> bit) & 1

        return field_value

    def format_bit_fields(
        self, value: int, bit_fields: List[Dict], mask: Optional[int] = None
    ) -> List[str]:
        """Format bit-field interpretations for a value.

        Args:
            value: The register value
            bit_fields: List of bit-field definitions
            mask: Optional mask to filter fields (only include fields with mask bits set)

        Returns:
            List of formatted bit-field strings
        """
        interpretations = []

        for field in bit_fields:
            field_name = field.get("name", "")
            bit_range = field.get("bits", "")

            if not bit_range:
                continue

            # If mask is provided, check if any bits of this field are in the mask
            if mask is not None:
                # Extract the field bits to see if they overlap with mask
                if ":" in bit_range:
                    parts = bit_range.split(":")
                    high = int(parts[0])
                    low = int(parts[1])
                    field_mask = ((1 << (high - low + 1)) - 1) << low
                else:
                    bit = int(bit_range)
                    field_mask = 1 << bit

                # Skip this field if it doesn't overlap with the mask
                if (field_mask & mask) == 0:
                    continue

            try:
                field_value = self.decode_bit_field_value(value, bit_range)

                # Format: "field_name=value"
                if field_name:
                    interp = f"{field_name}={field_value}"
                    interpretations.append(interp)
                else:
                    # No field name, just show value
                    interpretations.append(f"bits[{bit_range}]={field_value}")

            except (ValueError, IndexError):
                continue

        return interpretations

    def generate_comment(
        self,
        decoded_info: Dict,
        value: Optional[int] = None,
        mask: Optional[int] = None,
    ) -> str:
        """Generate comment string for register.

        Format:
        Tile(col, row) Offset 0xOFFSET Name: Register | Value 0xX: field1=val1, field2=val2

        Args:
            decoded_info: Decoded address information
            value: Optional register value for bit-field decoding
            mask: Optional mask value (for maskwrite32 operations)

        Returns:
            Comment string
        """
        col = decoded_info.get("col", "?")
        row = decoded_info.get("row", "?")
        offset = decoded_info.get("offset", "0x0")
        register = decoded_info.get("register", "unknown")

        # Ensure offset is in hex format with 5 hex digits (20 bits)
        if isinstance(offset, int):
            offset = f"0x{offset:05X}"
        elif not offset.startswith("0x"):
            try:
                offset_int = int(offset, 16)
                offset = f"0x{offset_int:05X}"
            except (ValueError, TypeError):
                pass
        else:
            # Already has 0x prefix, reformat to 5 digits
            try:
                offset_int = int(offset, 16)
                offset = f"0x{offset_int:05X}"
            except (ValueError, TypeError):
                pass

        # Build comment string
        comment_parts = [f"Tile({col}, {row}), Offset {offset}, Name: {register}"]

        # Add bit-field interpretations (if value provided and bit-fields exist)
        if value is not None and "bit_fields" in decoded_info:
            bit_fields = decoded_info["bit_fields"]
            interpretations = self.format_bit_fields(value, bit_fields, mask)

            if interpretations:
                interp_str = ", ".join(interpretations)
                if mask is not None:
                    comment_parts.append(
                        f"Mask 0x{mask:X}, Value 0x{value:X}: {interp_str}"
                    )
                else:
                    comment_parts.append(f"Value 0x{value:X}: {interp_str}")

        return " | ".join(comment_parts)

    def get_address_from_op(
        self, op, target_model
    ) -> tuple[
        Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]
    ]:
        """Extract address, row, col, value, and mask from an operation.

        For operations with column/row attributes, computes the full address.
        For operations without column/row, extracts them from the address.

        Args:
            op: The MLIR operation (opview)
            target_model: The AIE target model for address calculations

        Returns:
            Tuple of (address, row, col, value, mask)
            - address: The register offset (20 bits)
            - row: The tile row
            - col: The tile column
            - value: The value being written (if applicable)
            - mask: The mask value (if applicable, for maskwrite32)
        """
        address = None
        row = None
        col = None
        value = None
        mask = None

        # write32/maskwrite32 carry address/value/mask as SSA i32 operands
        # (materialized via arith.constant); address_patch's 'addr' and the
        # 'row'/'column' placement fields remain attributes. fold_constant_operand
        # folds the operand back to its constant integer (None if non-constant).
        # Imported here (not at module top) to preserve regdb's load-without-MLIR
        # property; aie.helpers.util pulls in the MLIR bindings.
        from aie.helpers.util import (  # pyright: ignore[reportMissingImports]
            fold_constant_operand,
        )

        # Get address - an SSA operand on write32/maskwrite32, or the 'addr'
        # attribute on address_patch.
        if hasattr(op, "address") and op.address is not None:
            address = fold_constant_operand(op.address)
        elif hasattr(op, "addr") and op.addr is not None:
            address = int(op.addr.value)

        # Get row and column if present (these remain attributes)
        if hasattr(op, "row") and op.row is not None:
            row = int(op.row.value)
        if hasattr(op, "column") and op.column is not None:
            col = int(op.column.value)

        # Get value if present (SSA operand)
        if hasattr(op, "value") and op.value is not None:
            value = fold_constant_operand(op.value)

        # Get mask if present (SSA operand, for maskwrite32)
        if hasattr(op, "mask") and op.mask is not None:
            mask = fold_constant_operand(op.mask)

        # If row/col not present, extract from address
        if address is not None and row is None and col is None:
            row = target_model.get_row_from_address(address)
            col = target_model.get_column_from_address(address)
            address = address - target_model.get_tile_address(col, row)

        return address, row, col, value, mask

    def annotate_operation(self, op, target_model) -> bool:
        """Add a 'comment' attribute to an operation with register info.

        Args:
            op: The MLIR operation to annotate
            target_model: The AIE target model

        Returns:
            True if annotation was added, False otherwise
        """
        # Import here to avoid circular imports and allow module to load without MLIR
        from aie.ir import (  # pyright: ignore[reportMissingImports]
            StringAttr,  # pyright: ignore[reportAttributeAccessIssue]
        )

        address, row, col, value, mask = self.get_address_from_op(op, target_model)

        if address is None:
            return False

        # If we have row/col from operation attributes, we need to construct
        # a full address for the decoder (which expects col/row encoded in address)
        if row is not None and col is not None:
            # Construct full address using target model
            full_address = target_model.get_tile_address(col, row) + (address & 0xFFFFF)
        else:
            # Address already contains col/row encoded
            full_address = address

        # Decode the address
        decoded = self.decoder.parse_address(full_address)
        if decoded is None:
            return False

        # Generate comment
        comment = self.generate_comment(decoded, value, mask)

        # Add comment attribute to the operation
        op.operation.attributes["comment"] = StringAttr.get(comment)

        return True

    def annotate_module(self, module) -> int:
        """Walk through module and annotate all relevant aiex.npu operations.

        Args:
            module: The MLIR module to annotate

        Returns:
            Number of operations annotated
        """
        # Import here to avoid circular imports and allow module to load without MLIR
        import aie.dialects.aie as aiedialect
        import aie.dialects.aiex as aiexdialect
        from aie.extras.util import find_ops  # pyright: ignore[reportMissingImports]

        # These op classes / enums come through compiled dialect bindings that
        # pyright can't see; fetch them dynamically so the static checker is happy.
        AIEDevice = getattr(aiedialect, "AIEDevice")
        DeviceOp = getattr(aiedialect, "DeviceOp")
        NpuWrite32Op = getattr(aiexdialect, "NpuWrite32Op")
        NpuBlockWriteOp = getattr(aiexdialect, "NpuBlockWriteOp")
        NpuMaskWrite32Op = getattr(aiexdialect, "NpuMaskWrite32Op")
        NpuAddressPatchOp = getattr(aiexdialect, "NpuAddressPatchOp")
        NpuControlPacketOp = getattr(aiexdialect, "NpuControlPacketOp")

        annotated_count = 0

        # Get device and target model
        devices = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, DeviceOp
            ),  # pyright: ignore[reportArgumentType]
        )

        if not devices:
            logger.warning("No aie.device found, using default npu1 target model")
            device = AIEDevice.npu1
        else:
            device = AIEDevice(int(devices[0].device))

        target_model = aiedialect.get_target_model(device)

        # Decode with the register database of the device's architecture
        AIEArch = getattr(aiedialect, "AIEArch")
        arch = AIEArch(target_model.get_target_arch())
        arch_name = "aie4" if arch == AIEArch.AIE4 else "aie2"
        if arch_name != self.decoder.arch:
            self.decoder = AIEAddressDecoder(arch=arch_name)

        # Find and annotate write32 operations
        write32_ops = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, NpuWrite32Op
            ),  # pyright: ignore[reportArgumentType]
        )
        for op in write32_ops:
            if self.annotate_operation(op.opview, target_model):
                annotated_count += 1

        # Find and annotate blockwrite operations
        blockwrite_ops = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, NpuBlockWriteOp
            ),  # pyright: ignore[reportArgumentType]
        )
        for op in blockwrite_ops:
            if self.annotate_operation(op.opview, target_model):
                annotated_count += 1

        # Find and annotate maskwrite32 operations
        maskwrite_ops = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, NpuMaskWrite32Op
            ),  # pyright: ignore[reportArgumentType]
        )
        for op in maskwrite_ops:
            if self.annotate_operation(op.opview, target_model):
                annotated_count += 1

        # Find and annotate address_patch operations
        address_patch_ops = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, NpuAddressPatchOp
            ),  # pyright: ignore[reportArgumentType]
        )
        for op in address_patch_ops:
            if self.annotate_operation(op.opview, target_model):
                annotated_count += 1

        # Find and annotate control_packet operations
        control_packet_ops = find_ops(
            module.operation,
            lambda o: isinstance(
                o.operation.opview, NpuControlPacketOp
            ),  # pyright: ignore[reportArgumentType]
        )
        for op in control_packet_ops:
            if self.annotate_operation(op.opview, target_model):
                annotated_count += 1

        return annotated_count

    def annotate_file(self, input_path: str, output_path: Optional[str] = None) -> int:
        """Load MLIR file, annotate it, and write output.

        Args:
            input_path: Path to input MLIR file
            output_path: Path to output file (None = stdout)

        Returns:
            Number of operations annotated
        """
        # Import here to avoid circular imports and allow module to load without MLIR
        from aie._mlir_libs import (  # pyright: ignore[reportMissingImports]
            get_dialect_registry,  # pyright: ignore[reportAttributeAccessIssue]
        )
        from aie.ir import (  # pyright: ignore[reportMissingImports]
            Context,  # pyright: ignore[reportAttributeAccessIssue]
            Location,  # pyright: ignore[reportAttributeAccessIssue]
            Module,  # pyright: ignore[reportAttributeAccessIssue]
        )

        # Read input file
        with open(input_path, "r") as f:
            mlir_str = f.read()

        # Parse and annotate
        with Context() as ctx, Location.unknown():
            # Register the AIE dialects with the context
            ctx.append_dialect_registry(get_dialect_registry())
            ctx.load_all_available_dialects()

            module = Module.parse(mlir_str)
            count = self.annotate_module(module)

            # Get the annotated MLIR string
            output_str = str(module)

        # Write output
        if output_path:
            with open(output_path, "w") as f:
                f.write(output_str)
            logger.info(
                "Annotated %d operations. Output written to: %s", count, output_path
            )
        else:
            # Write to stdout
            sys.stdout.write(output_str)
            logger.info("Annotated %d operations", count)

        return count


def parse_address_arg(addr_str: str) -> int:
    """Parse address from string (supports hex and decimal)."""
    addr_str = addr_str.strip()

    if addr_str.startswith("0x") or addr_str.startswith("0X"):
        return int(addr_str, 16)
    else:
        return int(addr_str)


# A simple CLI for testing
def main():
    parser = argparse.ArgumentParser(
        description="AIE Register Database - Decode addresses or annotate MLIR files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Decode an address
  %(prog)s 0x32000

  # Decode an address and show bit field definitions
  %(prog)s 0x32000 --show-bit-fields

  # Reverse lookup: find address for a register
  %(prog)s --col 0 --row 2 --register Core_Control

  # Reverse lookup with bit fields
  %(prog)s --col 0 --row 2 --register Core_Control -b

  # AIE4 (npu3) reverse lookup with bit fields
  %(prog)s --arch aie4 --col 0 --row 2 --register Timer_Control -b

  # Annotate MLIR file and write to output
  %(prog)s -a input.mlir -o output.mlir

  # Annotate MLIR file in place
  %(prog)s -a input.mlir --in-place

  # Annotate MLIR file and write to stdout
  %(prog)s -a input.mlir
        """,
    )

    parser.add_argument("address", nargs="?", help="Address to decode (hex or decimal)")
    parser.add_argument("--col", type=int, help="Column number (for reverse lookup)")
    parser.add_argument("--row", type=int, help="Row number (for reverse lookup)")
    parser.add_argument("--register", "-r", help="Register name (for reverse lookup)")
    parser.add_argument("--module", "-m", help="Module name (for reverse lookup)")
    parser.add_argument(
        "--memory-tile-rows",
        type=int,
        default=1,
        help="Number of memory tile rows (default: 1)",
    )

    # MLIR annotation options
    parser.add_argument(
        "-a",
        "--annotate",
        metavar="MLIR_FILE",
        help="Annotate MLIR file with register information",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file for annotated MLIR (default: stdout)",
    )
    parser.add_argument(
        "--in-place",
        "-i",
        action="store_true",
        help="Modify MLIR file in place (use with -a)",
    )
    parser.add_argument(
        "--arch",
        choices=sorted(AIEAddressDecoder.ARCHES),
        default="aie2",
        help="Architecture of the register database for address decoding "
        "(default: aie2; -a uses the architecture of the MLIR device)",
    )
    parser.add_argument(
        "--show-bit-fields",
        "-b",
        action="store_true",
        help="Show bit field definitions when decoding addresses",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    # MLIR annotation mode
    if args.annotate:
        # Determine output path
        if args.in_place:
            output_path = args.annotate
        else:
            output_path = args.output

        try:
            annotator = MLIRModuleAnnotator()
            annotator.annotate_file(args.annotate, output_path)
        except FileNotFoundError as e:
            logger.error("%s", e)
            return 1
        except Exception as e:
            logger.error("%s", e)
            import traceback

            traceback.print_exc()
            return 1
        return 0

    # Initialize decoder for address operations
    decoder = AIEAddressDecoder(arch=args.arch)

    # Reverse lookup mode
    if args.col is not None and args.row is not None and args.register:
        address = decoder.encode_address(args.col, args.row, args.register, args.module)

        if address:
            # Decode the address to get full information
            result = decoder.parse_address(address)
            # Format without delimiters
            print(
                decoder.format_result(
                    result,
                    include_delimiters=False,
                    show_bit_fields=args.show_bit_fields,
                )
            )
        else:
            logger.error("Could not find register '%s'", args.register)
            if args.module:
                logger.error("       in module '%s'", args.module)
            return 1

    # Forward lookup mode
    elif args.address:
        try:
            address = parse_address_arg(args.address)
            result = decoder.parse_address(address)
            print(decoder.format_result(result, show_bit_fields=args.show_bit_fields))
        except ValueError:
            logger.error("Invalid address format: %s", args.address)
            return 1
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
