// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "CheckpointFormat.hpp"

namespace BidirectionalInMemGraph
{

struct StorageAllocationDef
{
    using CFC = CoreOfFabricCoordinator;
    using SD = SchemaDefinition;
    using EB = EdgeBuilder;
    using SegmentBounds = std::array<CFC::FabricSegmentBounds, CFC::RECORD_BOOK_INTERNAL_SEGMENT_COUNT>;

    // The backing is an array of cells. Its byte size must also fit the
    // platform's object size and pointer difference limits.
    static uint64_t MAX_LAYOUT_CELLS;

    SegmentBounds DefaultSegments{};
    bool BuildStorage(CFC::FabricCache& cache, uint64_t numerical_cells = 0) noexcept;
private :

    static std::optional<uint64_t> LocalRecords_(CFC::FabricCache& cache) noexcept;
    static std::optional<uint64_t> DynamicRecords_(CFC::FabricCache& cache) noexcept;
    static constexpr uint64_t SegmentBegin_(const SegmentBounds& segments, FabricSegments segment) noexcept
    {
        return segments[static_cast<size_t>(segment)].BeginIndex;
    }
    static bool InitModelDescription_(CFC::FabricCache& cache, SegmentBounds& segments, uint64_t& cursor) noexcept;
    static void InitHotCache_(CFC::FabricCache& cache, const SegmentBounds& segments) noexcept;

public :
    static bool FabCacheValid(CFC::FabricCache& cache) noexcept;
    static bool MatchesLayout(const CFC::FabricCache& actual, const CFC::FabricCache& expected) noexcept;
    static bool ValidateFabricCache(const CFC::FabricCache& cache) noexcept;
    static constexpr bool IsSupportedSlotCount(uint64_t count) noexcept
    {
        return count > UNSIGNED_ZERO && count <= ADS::APC_INDEX_BOUND_SENTINAL;
    }
    static std::optional<uint64_t> AlignedLayoutEnd(uint64_t begin, uint64_t count, uint64_t cells_per_entry) noexcept;
    static bool ValidateSlotGeometry(uint32_t cells, uint16_t mask, uint32_t batch) noexcept;
    static bool PlanSlotLayouts(std::span<const CFC::SlotLayoutGroup> groups, CFC::FabricCache& cache, uint64_t& cells);

    template<class ReadLayout>
    static bool ValidateSlotLayouts(const CFC::FabricCache& cache, ReadLayout read) noexcept
    {
        if (cache.SegmentPoolBegin_ >= cache.SegmentPoolBegin_ || !IsSupportedSlotCount(cache.CountOfAPC_)) return false;
        const uint64_t total_cells = cache.SlabCellCount_ - cache.SegmentPoolBegin_;
        const uint64_t matrix_cells = cache.LayoutMatrixCellCount_;
        uint64_t numerical = 0;
        uint64_t matrix = 0;

        const auto ValidateRltnRow___ = [&](uint32_t index, uint32_t slot) noexcept -> bool
        {
            if (index == ADS::APC_INDEX_BOUND_SENTINAL) return true;
            return cache.HasRelationDomains() && index <= cache.CountOfAPC_ && index == slot;
        };
        
        for (uint32_t slot = 0; slot < cache.CountOfAPC_; slot++) 
        {
            CFC::SlotLayoutRecord row{};
            if (!read(slot, row) || row.DAGRank >= cache.CountOfAPC_ || 
                row.ReservedFor > cache.ModelDiaphragm_.ModelCapacity_ || row.NumericalOffset != numerical ||
                row.MatrixOffset != matrix || !
                ValidateSlotGeometry(row.CellCapacity, row.RegionMask, row.BatchCapacity)) 
            return false;
            const uint64_t row_cells = row.RegionCount() * SD::RegionSchemaCellCount();
            if (row.CellCapacity > (total_cells - numerical) ||
                row_cells > (matrix_cells - matrix)
            ) return false;

            if (!ValidateRltnRow___(row.RelationRows.Horizontal, slot) || 
                !ValidateRltnRow___(row.RelationRows.Vertical, slot)) return false;
            numerical += row.CellCapacity;
            matrix += row_cells;
        }
        return numerical == total_cells && matrix == matrix_cells;        
    }
};
}