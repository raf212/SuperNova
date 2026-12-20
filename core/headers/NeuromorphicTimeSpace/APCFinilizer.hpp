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
    friend class GMI::ModelGraphView;
    friend class HiddenFinalizer::SlotClaim;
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

    bool EmptyParentRelations_(FabricSegments domain, uint32_t slot) noexcept; // can be transfered to DAGMutationConf

    bool ReclaimRetiredSlotTemp_(uint32_t slot) noexcept;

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
    using SchemaChangeResult = HiddenFinalizer::SchemaChangeResult;
    using SlotClaim = HiddenFinalizer::SlotClaim;
    using ModelGraphView = GMI::ModelGraphView;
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

    // Acquire after resolving regions under maintenance. 
    // Existing raw region pins force Busy admission before a new claim can be created.
    SlotClaim ClaimModelSlots(GMI::ModelId owner, std::span<const uint32_t> slots);

    // An unassigned owned private region can be reinterpreted within the same physical extent.
    // Model-bound regions change shape through ModelIR.
    SchemaChangeResult ReshapeReservedRegion(GMI::ModelId owner, uint32_t slot, uint32_t generation,
        MacroColumnOfAPC column, uint32_t rows, uint32_t columns) noexcept;
    
};


}

#include "../../templates/NeuromorphicTimeSpace/VagueTemoraryPremativeFabric.tpp"
