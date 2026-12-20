// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "../FabricOrchestrators/HandleAndRetirement.hpp"
#include "../StorageManager/FabricAllocators.hpp"

namespace BidirectionalInMemGraph
{

    class FabricConstructor 
    {
        friend class AdaptivePackedCellContainer;
        friend class GMI::Dense::DenseMutationEngine;
    public:
        FabricExecutionGate& ExecutionGate() noexcept {return DisposableFCache___.ExecutionGate_;}
    protected:
        static constexpr uint8_t DEFAULT_INTERNAL_TRIES__ = 1u;
        using SeqLockedOperation = FabricToAPCLinker::SeqLockedOperation;
        using DSA = DescriptionOfAPC;
        using SD = SchemaDefinition;
        using CFC = CoreOfFabricCoordinator;
        using FabricCache = CFC::FabricCache;

        NumericalBacking NumericalBacking__{}; // NumericalBacking__
        RawPackedCellAllocator AllocatorOfFabric_{};

        FabricCache* FabCache_{nullptr};
        CFC::VolatileFabricCache DisposableFCache___{};

        bool HasModelStateOutsideSlab_() noexcept;
        bool IsSlotClaimed_(uint32_t slot) noexcept;
        
        uint64_t* NumericalBase_() noexcept { return DisposableFCache___.StorageBasePtr_; }

        void RefreshNumericalBase_() noexcept;

        uint64_t* ResolveCell_(uint64_t index) noexcept;

        GMI::ModelAPC* ModelAPC_(uint32_t slot) noexcept;

        constexpr bool IsCellStorageHot_(uint64_t index) noexcept;

        ADS::RangeOfAPC GetSegmentPoolRange(uint32_t slot) noexcept;

        bool ReadAFabricU64Directly(
            size_t slab_index,
            uint64_t& return_value
        ) noexcept;

        bool AtomicallyLoadReadAUnit(
            size_t slab_index,
            uint64_t& return_value
        ) noexcept;
        
        void DirectlyStoreFabricUnit64(size_t slab_index, uint64_t fabric_unit) noexcept;

        void AtomicallyStoreU64Fab(
            size_t slab_index, uint64_t fabric_unit, 
            std::memory_order mem_order = std::memory_order_release
        ) noexcept;

        bool CompareExchangeStrongFromFabric(
            size_t slab_index, 
            uint64_t& expected_packed_cell, 
            uint64_t desired_packed_cell,
            std::memory_order mem_order_success = std::memory_order_acq_rel,
            std::memory_order mem_order_failure = std::memory_order_acquire
        ) noexcept;

        bool CompareExchangeWeakInSlab(
            size_t slab_index, 
            uint64_t& expected_packed_cell, 
            uint64_t desired_packed_cell,
            std::memory_order mem_order_success = std::memory_order_acq_rel,
            std::memory_order mem_order_failure = std::memory_order_acquire
        ) noexcept;

        bool ForceNxLenMemCopy(
            size_t slab_starting_idx, 
            size_t number_of_cells, 
            const uint64_t* desired_cells
        ) noexcept;

        constexpr bool IsDesiredIndexValidInSLab(size_t desired_idx) noexcept;

        CFC::SlotLayoutRecord SlotLayout_(uint32_t slot) const noexcept;

        template<typename T>
        bool IsInternalBuffer(const T* data, size_t count) noexcept;
    
    public:
        const FabricCache* GetFabricCache() const noexcept {return FabCache_;}

        const CFC::VolatileFabricCache* GetDisposableCache() const noexcept {return &DisposableFCache___;}

        // The caller retains Fabric admission while inspecting backing geometry.
        bool ParticipatesInRelationDomain(FabricSegments domain, uint32_t slot) const noexcept;
    };

    class MatrixViewConstructor : public FabricConstructor
    {
        friend class FabricToAPCLinker;
        friend class AdaptivePackedCellContainer;
    public:
        using SD = SchemaDefinition;
    private:
        SD::RSSpan MutableMatrixViewRow_(uint32_t apc_slot) noexcept;
    protected:
        bool ConstructMatrixViewRecords_(size_t table_begin, size_t table_end) noexcept;

        bool PrepareMatrixViewRow_(
            uint32_t apc_slot,
            const SD::RegionSchemaTable& requested
        ) noexcept;

        void ClearMatrixViewRow_(uint32_t apc_slot) noexcept;

        bool InitializeRegionProtocolStorage_(uint32_t apc_slot) noexcept;
    
    public:
        SD::ConstRSSpan MatrixViewRow(uint32_t apc_slot) noexcept;
    };

    class APCHandleAndRetirement : public MatrixViewConstructor
    {
        friend class FabricToAPCLinker;

    protected:

        using HAS = HandleOfAPCStatic;

        HAS::StructuralHotRow* GetStructuralHotRow_(uint32_t slot) noexcept;

        HAS::ParentRowControl* ParentRowControl_(FabricSegments edge_table, uint32_t slot) noexcept;

        HAS::ChildListControl* ChildListControl_(FabricSegments edge_table, uint32_t slot) noexcept;

        uint32_t* ChildTailPtr_(FabricSegments edge_table, uint32_t slot) noexcept;

        uint64_t* GetAPCGenerationPtr_(uint32_t slot) noexcept;

        bool InitializeStructHotRowApcHandleTable_() noexcept;

        bool OpenAPCGeneration_(uint32_t slot, uint32_t generation) noexcept;

        bool CloseAPCGeneration_(uint32_t slot, uint32_t generation) noexcept;

        bool AdvanceClosedAPCGeneration_(uint32_t slot, uint32_t& generation_new) noexcept;

        std::optional<uint32_t> ReadFirstFreeAPCIdx_() noexcept;

        void UpdateFirstFreeIdx_(uint32_t& expected_value, uint32_t desired_value) noexcept;

        SeqLockedOperation SwitchDescriptionState(
            uint32_t slot,
            StateOfAPC updated_state,
            StateOfAPC desired_state,
            uint32_t max_tries = DEFAULT_MAX_TRIES
        ) noexcept;

        SeqLockedOperation ReadAPCStateAtomically_(
            uint32_t slot,
            HAS::LifeCycleControl& life_cycle,
            uint32_t max_tries = DEFAULT_INTERNAL_TRIES__
        ) noexcept;

        HAS::LifeCycleControl* LifeCycleControl_(uint32_t slot) noexcept
        {
            HAS::StructuralHotRow* const row = GetStructuralHotRow_(slot);
            return row ? &row->LifeCycle : nullptr;
        }

        bool IsOpenAPCGeneration_(
            uint32_t slot,
            uint32_t expected_generation
        ) noexcept
        {
            uint64_t* const cell = GetAPCGenerationPtr_(slot);
            return cell && HandleOfAPCStatic::IsOpenGeneration(
                std::atomic_ref<const uint64_t>(*cell).load(std::memory_order_acquire),
                expected_generation
            );
        }
    };

}

#include "../../../templates/NeuromorphicTimeSpace/FabricTableConstructors/FabricConstructor.tpp"