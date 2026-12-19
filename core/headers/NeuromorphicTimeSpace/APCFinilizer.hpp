// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "FabricTableConstructors/SlotClaim.hpp"

namespace BidirectionalInMemGraph
{

class APCFinilizer : public ConstructDAGOnEachAxis
{
    friend class AdaptivePackedCellContainer;
    friend class FabricToAPCLinker;
    friend class ModelRuntime;
    friend class GMI::Dense::DenseMutationEngine;
    friend class GMI::ModelViewGraph;
private:
    bool RetireAPC_(
        uint32_t slot,
        uint32_t generation,
        uint32_t max_tries = DEFAULT_MAX_TRIES,
        GMI::ModelId reserved_owner = GMI::NO_MODEL
    ) noexcept;

    bool CreateAPCFromReserved_(uint32_t slot, AdaptivePackedCellContainer& desired_apc, const SD::RegionSchemaTable& region_schemas,
        uint32_t tries, bool override_table) noexcept;

    bool CommitAPCRetirement_(uint32_t slot, uint32_t generation, uint32_t max_tries) noexcept;

    bool ReclaimRetiredSlotTemp_(uint32_t slot) noexcept;

    constexpr bool IsNodePolicyReConfigurable_(const SD::RegionSchemaTable& table) noexcept;
protected:

    bool GetExistingAPC_(
        uint32_t slot,
        AdaptivePackedCellContainer& apc,
        APCUseScope& apc_use,
        std::optional<uint32_t> expected_generation = std::nullopt
    ) noexcept;

    bool BindExistingAPCSnapshot_(
        uint32_t slot,
        AdaptivePackedCellContainer& apc,
        std::optional<uint32_t> expected_generation = std::nullopt
    ) noexcept;

    std::optional<uint32_t> GetASlotForNewAPCLink() noexcept;        

    SeqLockedOperation ResolveChildLocator_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t locator,
        AdaptivePackedCellContainer& child
    ) noexcept;

    AdaptivePackedCellContainer FindParent_(
        uint32_t child_slot,
        uint32_t child_generation,
        FabricSegments edge_table,
        uint32_t relation_ordinal,
        FabricToAPCLinker::RelationOparation* result_ptr = nullptr,
        uint32_t max_tries = DEFAULT_MAX_TRIES
    ) noexcept;

    AdaptivePackedCellContainer FindFirstChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        FabricToAPCLinker::RelationOparation* result_ptr = nullptr,
        uint32_t max_tries = DEFAULT_MAX_TRIES
    ) noexcept;

    AdaptivePackedCellContainer FindLastChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        FabricToAPCLinker::RelationOparation* result_ptr = nullptr,
        uint32_t max_tries = DEFAULT_MAX_TRIES
    ) noexcept;

    AdaptivePackedCellContainer FindNextChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t current_relation_locator,
        FabricToAPCLinker::RelationOparation* result_ptr = nullptr,
        uint32_t max_tries = DEFAULT_MAX_TRIES
    ) noexcept;

    AdaptivePackedCellContainer FindPreviousChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t current_relation_locator,
        FabricToAPCLinker::RelationOparation* result_ptr = nullptr,
        uint32_t max_tries = DEFAULT_MAX_TRIES
    ) noexcept;

public:
    enum class ReservedAPCResult : uint8_t
    {
        Opened = 0,
        Busy = 1,
        Invalid = 2,
        Unavaliavle = 3,
        Failed = 4
    };

    bool OpenAPC(uint32_t slot, uint32_t generation, AdaptivePackedCellContainer& apc) noexcept;

    void NotifyExternalStructuralCommits(uint64_t count) noexcept;

    bool CreateAPC(
        AdaptivePackedCellContainer& desired_apc,
        const SD::RegionSchemaTable& region_schemas,
        uint32_t internal_max_tries = DEFAULT_MAX_TRIES,
        bool override_table = false
    ) noexcept;

    template<class DT>
    SNTOComputerBridge<DT> PinNumericRegion(
        uint32_t slot,
        MacroColumnOfAPC column,
        uint32_t ordinal,
        std::optional<uint32_t> generation
    ) noexcept;

    ReservedAPCResult OpenReservedAPC(GMI::ModelId owner, AdaptivePackedCellContainer& apc,
        uint32_t slot, const SD::RegionSchemaTable& schema) noexcept;

    bool RetireReservedAPC(GMI::ModelId owner, AdaptivePackedCellContainer& apc) noexcept;
    
};


}

#include "../../templates/NeuromorphicTimeSpace/VagueTemoraryPremativeFabric.tpp"
