// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{

    SchemaDefinition::RSSpan MatrixViewConstructor::MutableMatrixViewRow_(uint32_t apc_slot) noexcept
    {
        const CFC::SlotLayoutRecord profile = SlotLayout_(apc_slot);
        if (profile.RegionMask == 0) return {};
        uint64_t* row_cells = DisposableFCache___.SlabBasePtr_ +
            FabCache_->MatrixViewTableBeginIndex_ + profile.MatrixOffset;
        SD::RegionSchemaRecord* row = std::launder(reinterpret_cast<SD::RegionSchemaRecord*>(row_cells));
        return SD::RSSpan(row, profile.RegionCount());
    }

    SchemaDefinition::ConstRSSpan MatrixViewConstructor::MatrixViewRow(uint32_t apc_slot) noexcept
    {
        return MutableMatrixViewRow_(apc_slot);
    }


    bool MatrixViewConstructor::ConstructMatrixViewRecords_(size_t table_begin, size_t table_end) noexcept
    {
        const uint64_t required_cells = FabCache_->LayoutMatrixCellCount_;
        const size_t total_records = required_cells / SD::RegionSchemaCellCount();

        if (
            !DisposableFCache___.SlabBasePtr_ ||
            table_begin >= table_end ||
            table_end - table_begin != required_cells ||
            table_end > FabCache_->SlabCellCount_
        )
        {
            return false;
        }
        
        std::byte* bytes = reinterpret_cast<std::byte*>(DisposableFCache___.SlabBasePtr_ + table_begin);
        for (size_t i = 0; i < total_records; i++)
        {
            void* place = static_cast<void*>(bytes + (i * sizeof(SD::RegionSchemaRecord)));
            std::construct_at(reinterpret_cast<SD::RegionSchemaRecord*>(place), SD::RegionSchemaRecord{});
        }
        return true;
    }

    bool MatrixViewConstructor::PrepareMatrixViewRow_(
        uint32_t apc_slot,
        const SD::RegionSchemaTable& requested
    ) noexcept
    {
        const CFC::SlotLayoutRecord profile = SlotLayout_(apc_slot);
        SD::RSSpan destination = MutableMatrixViewRow_(apc_slot);
        if (destination.empty())
        {
            return false;
        }
        
        SD::RegionSchemaTable prepared{};
        uint16_t observed_mask = UNSIGNED_ZERO;
        uint8_t prepared_count = UNSIGNED_ZERO;
        uint32_t cursor = SD::AlignRegionCells(UNSIGNED_ZERO);

        for (uint8_t i = 0; i < ADS::CountOfMacroColumn(); i++)
        {
            const SD::RegionSchemaRecord& source = requested[i];
            const MacroColumnOfAPC expected_region = static_cast<MacroColumnOfAPC>(i);
            if (
                source.Region != expected_region ||
                prepared_count >= prepared.size()
            )
            {
                return false;
            }

            if (SD::HasSchemaFlag(source.Flags, SD::SchemaFlags::REGION_DISABLED))
            {
                continue;
            }

            SD::RegionSchemaRecord record = source;
            record.CellOffset = SD::AlignRegionCells(cursor);

            if (
                SD::HasSchemaFlag(record.Flags, SD::SchemaFlags::BATCHED_LAST_DIM) &&
                record.MatrixWidth != profile.BatchCapacity
            )
            {
                return false;
            }
            
            if (!SD::FreshProtocolState(record))
            {
                return false;
            }

            if (!SD::ValidateStortedRegionSchema(
                record,
                profile.CellCapacity,
                profile.BatchCapacity
            ))
            {
                return false;
            }
            
            cursor = record.CellOffset + record.CellCount;
            observed_mask = static_cast<uint16_t>(observed_mask | ADS::RegionBit(expected_region));
            if (!GMI::GetModelIR(*FabCache_, DisposableFCache___.SlabBasePtr_).Accept(record)) 
            {
                return false;
            }
            record.Flags = static_cast<SD::SchemaFlags>(
                static_cast<uint8_t>(record.Flags) |
                static_cast<uint8_t>(SD::SchemaFlags::SEALED)
            );

            prepared[prepared_count++] = record;
        }
        
        if (
            observed_mask != profile.RegionMask ||
            prepared_count != profile.RegionCount()
        )
        {
            return false;
        }
        
        for (uint8_t i = 0; i < prepared_count; i++)
        {
            destination[i] = prepared[i];
        }
        return true;
    }

    void MatrixViewConstructor::ClearMatrixViewRow_(uint32_t apc_slot) noexcept
    {
        for (SD::RegionSchemaRecord& record : MutableMatrixViewRow_(apc_slot))
        {
            record = SD::RegionSchemaRecord{};
        };
    }

    bool MatrixViewConstructor::InitializeRegionProtocolStorage_(uint32_t apc_slot) noexcept
    {
        const ADS::RangeOfAPC range = GetSegmentPoolRange(apc_slot);
        if (!range.IsValid) return false;
        SD::RSSpan row = MutableMatrixViewRow_(apc_slot);
        if (row.empty()) return false;

        for (SD::RegionSchemaRecord& schema : row)
        {
            if (schema.Protocol != SD::SchemaProtocols::MPMC_FIXED_RECORD_QUEUE)
            {
                continue;
            }
            
            const std::optional<uint32_t> matrix_cells = SD::MatrixCellCount(schema);
            const std::optional<uint32_t> stride_cells = SD::RecordStrideCells(schema);
            const std::optional<uint32_t> record_count = SD::LogicalRecordCount(schema);

            if (
                !matrix_cells.has_value() ||
                !stride_cells.has_value() ||
                !record_count.has_value()
            )
            {
                return false;
            }
            
            schema.EnqueuePosition = UNSIGNED_ZERO;
            schema.DequeuePosition = UNSIGNED_ZERO;

            for (uint32_t i = 0; i < record_count.value(); i++)
            {
                const std::size_t sequense_cell = range.BeginIndex + schema.CellOffset +
                    (static_cast<size_t>(i) * stride_cells.value()) + matrix_cells.value();
                if (sequense_cell >= range.EndIndex)
                {
                    return false;
                }
                *ResolveCell_(sequense_cell) = i;
            }
        }
        
        return true;
    }

}