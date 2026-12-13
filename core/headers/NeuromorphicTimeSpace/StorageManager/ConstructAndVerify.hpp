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
    bool BuildStorage(CFC::FabricCache& cache) noexcept;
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
        return count > UNSIGNED_ZERO && count < ADS::APC_INDEX_BOUND_SENTINAL;
    }
    static std::optional<uint64_t> AlignedLayoutEnd(uint64_t begin, uint64_t count, uint64_t cells_per_entry) noexcept;
};
}
