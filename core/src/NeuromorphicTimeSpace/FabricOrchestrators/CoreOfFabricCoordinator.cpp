// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph 
{
    using CFC = CoreOfFabricCoordinator;

    bool CFC::IsValidEdgeTable(FabricSegments table_class) noexcept
    {
        return
            table_class == FabricSegments::VALUE_PARENT_EDGE_TABLE_H ||
            table_class == FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V;
    }

    size_t CFC::DefaultFabricAlignment16Cell(size_t value) noexcept
    {
        const uint8_t alignment_value_15 = 16 - 1;
        return (value + alignment_value_15) & ~static_cast<size_t>(alignment_value_15);
    }

    uint64_t CFC::GetStartingOfAnyFabricTable_(FabricSegments table_class) noexcept
    {
        const uint64_t offset = static_cast<uint64_t>(table_class) * CFC::RECORD_BOOK_WIDTH;
        const uint64_t entry = DefaultFabricAlignment16Cell(FABRIC_UNIT_COUNT)  + offset;
        return entry;        
    }

    bool CFC::RelationDomains::Available(FabricSegments domain) const noexcept
    {
        switch (domain) 
        {
            case FabricSegments::VALUE_PARENT_EDGE_TABLE_H:
                return Horizontal;
            case FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V:
                return Vertical;
            default:
                return false;
        }
    }

    bool CFC::RelationDomainCounts::Valid(FabricSegments domain) noexcept
    {
        switch (domain) 
        {
            case FabricSegments::VALUE_PARENT_EDGE_TABLE_H:
                return Horizontal != ADS::APC_INDEX_BOUND_SENTINAL;
            case FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V:
                return Vertical != ADS::APC_INDEX_BOUND_SENTINAL;
            default:
                return false;
        }
    }

namespace GMI {
    ModelIR GetModelIR(
        const CFC::FabricCache& cache,
        const uint64_t* hot
    ) noexcept
    {
        const std::byte* cursor = reinterpret_cast<const std::byte*>(
            hot + cache.ModelDiaphragm_.LocalDirectoryBeginIdx_
        );

        ModelIR result{};
        const auto Take___ = [&cursor]<class T>(size_t count) noexcept -> std::span<const T>
        {
            const T* ptr = reinterpret_cast<const T*>(cursor);
            cursor += count * sizeof(T);
            return {ptr, count};
        };

        result.Description = Take___.template operator()<IndividualModelDescription>(cache.ModelDiaphragm_.ModelCount_);
        result.Dependencies = Take___.template operator()<ModelDependency>(cache.ModelDiaphragm_.ModelDependencyCount_);
        result.Layers = Take___.template operator()<LayerDescription>(cache.ModelDiaphragm_.LayerCount_);
        result.LayerAPCs = Take___.template operator()<ModelAPC>(cache.ModelDiaphragm_.APCRecordCount_);
        result.Dynamics = {cursor, cache.ModelDiaphragm_.ModelDynamicsByteCount_};
        return result;
    }
}
}