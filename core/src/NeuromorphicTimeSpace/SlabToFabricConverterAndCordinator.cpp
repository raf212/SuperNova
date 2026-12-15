// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{

    uint64_t* SlabToFabricConverterAndCordinator::AllocatePackedCellRaw_(size_t count_of_cells) noexcept
    {
        return AllocatorOfFabric_.Allocate(count_of_cells);
    }

    void SlabToFabricConverterAndCordinator::FreeRawPackedCells_(uint64_t* data, size_t cell_count) noexcept
    {
        AllocatorOfFabric_.Free(data, cell_count);
    }

    void SlabToFabricConverterAndCordinator::ResetScalarsofTheFabric_() noexcept
    {
        DisposableFCache___.TrackDAGRevision_.store(false, std::memory_order_release);
        DisposableFCache___.FabricInitialized_.store(false, std::memory_order_release);
        DisposableFCache___.InitializationInProgress_.store(false, std::memory_order_release);

        NumericalBacking__.Close();
        DisposableFCache___.BackingOwnership_ = CoreOfFabricCoordinator::FabricBackigOwnership::NONE;
        DisposableFCache___.SlabBasePtr_ = nullptr;
        FabCache_ = nullptr;
        DisposableFCache___.StorageBasePtr_ = nullptr;
        DisposableFCache___.HotCellCount_ = UNSIGNED_ZERO;
    }

    bool SlabToFabricConverterAndCordinator::QuiesceFabric_() noexcept
    {
        if (!DisposableFCache___.SlabBasePtr_ || !FabCache_)
        {
            return false;
        }

        DisposableFCache___.FabricInitialized_.store(false, std::memory_order_release);
        for (uint32_t i = 0; i < FabCache_->CountOfAPC_; i++)
        {
            uint64_t* control_cell = GetAPCGenerationPtr_(i);
            if (!control_cell)
            {
                return false;
            }
            
            std::atomic_ref<uint64_t>(*control_cell).fetch_or(HandleOfAPCStatic::CLOSED_MASK, std::memory_order_acq_rel);
        }

        for (uint32_t i = 0; i < FabCache_->CountOfAPC_; i++)
        {
            uint64_t* control_cell = GetAPCGenerationPtr_(i);
            if (!control_cell)
            {
                return false;
            }
            std::atomic_ref<uint64_t> control(*control_cell);
            for (;;)
            {
                HandleOfAPCStatic::ControlValues values = HandleOfAPCStatic::ReadControlCell(
                    control.load(std::memory_order_acquire)
                );
                if (values.ActiveAccess == UNSIGNED_ZERO)
                {
                    break;
                }
                std::this_thread::yield();
            }
        }
        
        return true;
    }


    bool SlabToFabricConverterAndCordinator::ReopenLiveAPCGenerations_() noexcept
    {
        if (!DisposableFCache___.SlabBasePtr_ || !FabCache_)
        {
            return false;
        }

        for (uint32_t i = 0; i < FabCache_->CountOfAPC_; i++)
        {
            uint64_t* control_cell = GetAPCGenerationPtr_(i);
            if (!control_cell)
            {
                return false;
            }

            const uint64_t raw = std::atomic_ref<uint64_t>(*control_cell).load(std::memory_order_acquire);
            const HandleOfAPCStatic::ControlValues values = HandleOfAPCStatic::ReadControlCell(raw);
            if (
                values.ActiveAccess != UNSIGNED_ZERO ||
                !values.Closed ||
                !HandleOfAPCStatic::IsGenerationValid(values.Generation)
            )
            {
                return false;
            }

            HAS::LifeCycleControl state{};

            if (ReadAPCStateAtomically_(i, state) != SeqLockedOperation::FOUND)
            {
                return false;
            }
            
            if (state.State == StateOfAPC::RESERVED)
            {
                return false;
            }
            
            if (state.State == StateOfAPC::LIVE)
            {
                if (!OpenAPCGeneration_(i, values.Generation))
                {
                    return false;
                }   
            }
        }
        return true;
    }

    struct SlabToFabricConverterAndCordinator::InitFlagReset
    {
        std::atomic<bool>& Flag;
        ~InitFlagReset()
        {
            Flag.store(false, std::memory_order_release);
        }
    };

    bool SlabToFabricConverterAndCordinator::InitSlabAndCache__(const CFC::FabricInitConf& storage, CFC::FabricCache& cache) noexcept
    {
        const size_t  physical_cells = storage.SegmentPoolPath.empty() ?
            cache.SlabCellCount_ : cache.SegmentPoolBegin_;

        DisposableFCache___.SlabBasePtr_ = AllocatePackedCellRaw_(physical_cells);
        if (!DisposableFCache___.SlabBasePtr_) return false;
        
        std::fill_n(DisposableFCache___.SlabBasePtr_, physical_cells, uint64_t{UNSIGNED_ZERO});

        FabCache_ = cache.Construct(DisposableFCache___.SlabBasePtr_);
        DisposableFCache___.HotCellCount_ = physical_cells;
        DisposableFCache___.BackingOwnership_ = CFC::FabricBackigOwnership::OWNED;
        if (
            !storage.SegmentPoolPath.empty() &&
            !NumericalBacking__.Create(
                storage.SegmentPoolPath,
                (cache.SlabCellCount_ - cache.SegmentPoolBegin_)
            )
        ) 
        {
            return false;
        }
        RefreshNumericalBase_();
        FabCache_->ModelDiaphragm_.DynamicsRevision_ = storage.DynamicRevision;
        return true;
    }

    void SlabToFabricConverterAndCordinator::InitModelStorage__(
        const GMI::ModelIR& ir,
        std::byte* directory
    ) noexcept
    {
        const auto Copy___ = [&directory]<class T>(std::span<const T> values) noexcept -> void
        {
            if (!values.empty()) 
            {
                std::memcpy(directory, values.data(), values.size_bytes());
                directory += values.size_bytes();
            }
        };
        Copy___(ir.Description);
        Copy___(ir.Dependencies);
        Copy___(ir.Layers);
        Copy___(ir.LayerAPCs);

        if (!ir.Dynamics.empty()) 
        {
            std::memcpy(directory, ir.Dynamics.data(), ir.Dynamics.size());
        }
    }

    bool SlabToFabricConverterAndCordinator::InitMatrixRegionTable__(const StorageAllocationDef& layout) noexcept
    {
        for (const CFC::FabricSegmentBounds& range : layout.DefaultSegments)
        {
            WriteARecordBookOfTSCEntry_(
                range.OwnerTableOfTheBounds, 
                range.BeginIndex, 
                range.EndIndex
            );
        }

        const CFC::FabricSegmentBounds& matrix_table_bounds = layout.DefaultSegments[
            static_cast<uint8_t>(FabricSegments::MATRIX_VIEW_TABLE)
        ];

        if (!ConstructMatrixViewRecords_(matrix_table_bounds.BeginIndex, matrix_table_bounds.EndIndex)) 
        {
            return false;
        }

        if (FabCache_->HasDefaultRegionTable_) 
        {
            for (uint32_t s = 0; s < FabCache_->CountOfAPC_; s++) 
            {
                if (
                    !PrepareMatrixViewRow_(s, DisposableFCache___.DefaultRegionTable_) ||
                    (
                        !IsDiskPaged() &&
                        !InitializeRegionProtocolStorage_(s)
                    )
                ) 
                {
                    return false;
                }
            }
        }
        return true;
    }
    
    bool SlabToFabricConverterAndCordinator::InitializeFabric(
        uint32_t slot_count,
        uint32_t slot_cell_count,
        const SchemaDefinition::FabricRegionConfig& region_conf,
        uint32_t max_direct_parent_per_axis,
        const CFC::FabricInitConf& storage
    ) noexcept
    {
        const CFC::SlotLayoutGroup group{
            slot_count, slot_cell_count, region_conf.BatchCapacity, region_conf.ActiveRegionMask
        };
        CFC::FabricCache cache{};
        cache.FormateVersion_ = CFC::FORMAT_VERSION;
        cache.MaxDirectParentsPerAxis_ = max_direct_parent_per_axis;
        cache.HasDefaultRegionTable_ = region_conf.IsDefault;
        uint64_t numerical_cells{};
        const std::span groups{&group, 1};
        if (!StorageAllocationDef::PlanSlotLayouts(groups, cache, numerical_cells)) return false;
        return InitializeFabric_(cache, numerical_cells, groups, storage);
    }

    bool SlabToFabricConverterAndCordinator::InitializeFabric(
        std::span<const CFC::SlotLayoutGroup> groups,
        uint32_t max_direct_parent_per_axis,
        const CFC::FabricInitConf& storage
    ) noexcept
    {
        CFC::FabricCache cache{};
        cache.FormateVersion_ = CFC::FORMAT_VERSION;
        cache.MaxDirectParentsPerAxis_ = max_direct_parent_per_axis;
        uint64_t numerical_cells{};
        if (!StorageAllocationDef::PlanSlotLayouts(groups, cache, numerical_cells)) return false;
        return InitializeFabric_(cache, numerical_cells, groups, storage);
    }

    void SlabToFabricConverterAndCordinator::InitSlotLayouts_(
        std::span<const CFC::SlotLayoutGroup> groups, std::span<const uint32_t> ranks
    ) noexcept
    {
        uint32_t slot = 0;
        uint64_t matrix = 0;
        uint64_t numerical = 0;
        uint64_t* destination = DisposableFCache___.SlabBasePtr_ + FabCache_->SlotLayoutTableBegin();
        for (const CFC::SlotLayoutGroup& group : groups)
        {
            const uint64_t row_cells = std::popcount(group.RegionMask) * SD::RegionSchemaCellCount();
            for (uint32_t i = 0; i < group.SlotCount; ++i)
            {
                const CFC::SlotLayoutRecord record{
                    numerical, matrix, group.CellCapacity, group.BatchCapacity, group.RegionMask, group.ReservedFor,
                    ranks.empty() ? slot : ranks[slot]
                };
                ++slot;
                std::memcpy(destination, &record, sizeof(record));
                destination += CFC::SLOT_LAYOUT_CELLS;
                numerical += group.CellCapacity;
                matrix += row_cells;
            }
        }
    }

    bool SlabToFabricConverterAndCordinator::InitializeFabric_(
        CFC::FabricCache cache, uint64_t numerical_cells,
        std::span<const CFC::SlotLayoutGroup> groups, const CFC::FabricInitConf& storage
    ) noexcept
    {
        ExclusiveLease exc_phase = DisposableFCache___.ExecutionGate_.TryMaintenance();
        if (!exc_phase || HasModelStateOutsideSlab_()) return false;
        bool expected = false;
        if (
            !DisposableFCache___.InitializationInProgress_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)
        ) 
        {
            return false;
        }

        InitFlagReset flag{DisposableFCache___.InitializationInProgress_};
        const RawPackedCellAllocator allocator =  storage.HostAlloc ? *storage.HostAlloc : RawPackedCellAllocator{};
        const GMI::ModelIR& ir = storage.ModelDescription;

        const uint64_t model_capacity = storage.MaxModelCount == 0 ? ir.Description.size() : storage.MaxModelCount;
        if (
            !allocator.IsValid() || !storage.DynamicRevision ||
            !GMI::IsModelCountRepresentable(model_capacity) || ir.Description.size() > model_capacity ||
            (!storage.SlotDAGRanks.empty() && storage.SlotDAGRanks.size() != cache.CountOfAPC_) ||
            std::ranges::any_of(storage.SlotDAGRanks, [&](uint32_t rank) { return rank >= cache.CountOfAPC_; }) ||
            !ir.Valid(cache.CountOfAPC_) ||
            std::ranges::any_of(groups, [&](const CFC::SlotLayoutGroup& group) {
                return group.ReservedFor > model_capacity;
            })
        ) 
        {
            return false;
        }

        for (const GMI::ModelAPC& assignment : ir.LayerAPCs) 
        {
            if (assignment.Generation != UNSIGNED_ZERO) return false;
        }

        cache.ModelDiaphragm_.ModelCapacity_ = static_cast<uint16_t>(model_capacity);
        cache.SegmentPoolDiskByteOffset_ = storage.ModelDirectoryCapacityCells;
        cache.ModelDiaphragm_.ModelCount_ = static_cast<uint16_t>(ir.Description.size());
        cache.ModelDiaphragm_.ModelDependencyCount_ = static_cast<uint32_t>(ir.Dependencies.size());
        cache.ModelDiaphragm_.ModelDynamicsByteCount_ = ir.Dynamics.size();
        cache.ModelDiaphragm_.LayerCount_ = static_cast<uint32_t>(ir.Layers.size());
        cache.ModelDiaphragm_.APCRecordCount_ = static_cast<uint32_t>(ir.LayerAPCs.size());

        StorageAllocationDef layout;
        if (!layout.BuildStorage(cache, numerical_cells) ||
            cache.SegmentPoolBegin_ > storage.MaxMetadataCells ||
            cache.SlabCellCount_ - cache.SegmentPoolBegin_ > storage.MaxNumericalCells)
        {
            return false;
        }
        Numerics::Replacement replacement{*this};
        AllocatorOfFabric_ = allocator;

        if (!InitSlabAndCache__(storage, cache)) return false;

        InitModelStorage__(
            ir,
            reinterpret_cast<std::byte*>(DisposableFCache___.SlabBasePtr_ + cache.ModelDiaphragm_.LocalDirectoryBeginIdx_)
        );

        InitSlotLayouts_(groups, storage.SlotDAGRanks);

        if (!InitMatrixRegionTable__(layout)) return false;
        
        //IDELS
        IdleAFabricTableClassRangesMemory_(FabricSegments::WORK_QUEUE);

        if (
            !InitializeStructHotRowApcHandleTable_() ||
            (cache.HasRelationDomains() &&
                (!InitializeEdgeTable_(FabricSegments::VALUE_PARENT_EDGE_TABLE_H) ||
                 !InitializeEdgeTable_(FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V)))
        ) 
        {
            return false;
        }

        if (
            IsDiskPaged() &&
            storage.Cache == CFC::NumericalCachePolicy::PRE_TOUCHED
        ) 
        {
            NumericalBacking__.WarmAll();
        }

        std::vector<GMI::SlotAssignment> assignments;
        if (!ValidateAttachedFabricLayout_(assignments, true)) return false;

        NumericalBacking__.CommitCreation();
        DisposableFCache___.SlotAssignments_.swap(assignments);
        DisposableFCache___.SealedDAGRevision_.store(replacement.Revision() + 1, std::memory_order_release);
        DisposableFCache___.FabricInitialized_.store(true, std::memory_order_release);
        (void) ExecutionGate().ConfirmedRestored();
        replacement.Commit();
        return true;
    }

    void SlabToFabricConverterAndCordinator::ShutDownFabric() noexcept
    {
        // Preserve the original blocking/draining shutdown contract.
        // Disallow fresh Fabric access before waiting for existing read pins.
        if (ExecutionGate().EpochOwnedByCaller()) return;
        bool was_initialized;
        {
            std::lock_guard lock(DisposableFCache___.ModelClaims_.Mutex);
            if (DisposableFCache___.ModelClaims_.ActiveCount.load(std::memory_order_relaxed) != 0) return;
            was_initialized = DisposableFCache___.FabricInitialized_.exchange(false, std::memory_order_acq_rel);
        }
        ExclusiveLease phase = ExecutionGate().TryMaintenance();
        while (!phase)
        {
            std::this_thread::yield();
            phase = ExecutionGate().TryMaintenance();
        }

        uint64_t* old_ptr = DisposableFCache___.SlabBasePtr_;
        const size_t old_count = DisposableFCache___.HotCellCount_;
        const CFC::FabricBackigOwnership old_ownership = DisposableFCache___.BackingOwnership_;
        if (
            old_ptr &&
            FabCache_ &&
            was_initialized
        )
        {
            QuiesceFabric_();
        }
        DisposableFCache___.SlabBasePtr_ = nullptr;
        FabCache_ = nullptr;
        DisposableFCache___.HotCellCount_ = UNSIGNED_ZERO;
        DisposableFCache___.BackingOwnership_ = CFC::FabricBackigOwnership::NONE;
        DisposableFCache___.FabricInitialized_.store(false, std::memory_order_release);

        if (old_ptr && old_ownership == CFC::FabricBackigOwnership::OWNED)
        {
            FreeRawPackedCells_(old_ptr, old_count);
        }

        DisposableFCache___.SealedDAGRevision_.fetch_add(1u, std::memory_order_release);
        ResetScalarsofTheFabric_();
        std::vector<GMI::SlotAssignment>{}.swap(DisposableFCache___.SlotAssignments_);
        std::lock_guard lock(DisposableFCache___.ModelClaims_.Mutex);
        DisposableFCache___.DenseRoots_.clear();
    }

    bool SlabToFabricConverterAndCordinator::ValidateAttachedFabricLayout_(
        std::vector<GMI::SlotAssignment>& assignments, bool initial_ir_validated
    ) noexcept
    {
        if (
            !FabCache_ || !DisposableFCache___.SlabBasePtr_ ||
            !StorageAllocationDef::ValidateFabricCache(*FabCache_)
        ) 
        {
            return false;
        }

        const GMI::ModelIR ir =
            GMI::GetModelIR(*FabCache_, DisposableFCache___.SlabBasePtr_);

        if (!StorageAllocationDef::ValidateSlotLayouts(*FabCache_, [&](uint32_t slot, CFC::SlotLayoutRecord& row) {
            row = SlotLayout_(slot);
            return true;
        }))
        {
            return false;
        }
        if ((!initial_ir_validated && !ir.Valid(FabCache_->CountOfAPC_)) ||
            !ValidateLayer_(ir, assignments))
        {
            return false;
        }


        StorageAllocationDef layout{};
        CFC::FabricCache expected = *FabCache_;
        if (!layout.BuildStorage(expected, FabCache_->SlabCellCount_ - FabCache_->SegmentPoolBegin_)) return false;
        for (const CFC::FabricSegmentBounds& range : layout.DefaultSegments) 
        {
            if (
                range.BeginIndex != range.EndIndex &&
                !CheckRecordBookRange_(range.OwnerTableOfTheBounds, range.BeginIndex, range.EndIndex)
            ) 
            {
                return false;
            }
        }

        for (uint32_t s = 0; s < FabCache_->CountOfAPC_; s++) 
        {
            const CFC::SlotLayoutRecord profile = SlotLayout_(s);
            if (profile.ReservedFor > FabCache_->ModelDiaphragm_.ModelCount_)
            {
                HAS::LifeCycleControl state{};
                if (ReadAPCStateAtomically_(s, state) != SeqLockedOperation::FOUND ||
                    state.State != StateOfAPC::FREE)
                {
                    return false;
                }
            }
            const SD::ConstRSSpan row = MatrixViewRow(s);
            if (row.size() != profile.RegionCount())
            {
                return false;
            }
            uint16_t mask = UNSIGNED_ZERO;
            uint64_t previous_end = UNSIGNED_ZERO;
            for (const SD::RegionSchemaRecord& schema : row) 
            {
                if (SD::HasSchemaFlag(schema.Flags, SD::SchemaFlags::REGION_DISABLED)) 
                {
                    continue;
                }
                const GMI::ModelId assigned = assignments.empty() ? GMI::NO_MODEL : assignments[s].Owner;
                const GMI::ModelId owner = assigned == GMI::NO_MODEL ? profile.ReservedFor : assigned;
                if (schema.ModelInstance != owner) return false;
                if (
                    static_cast<uint8_t>(schema.Region) >= ADS::CountOfMacroColumn() ||
                    (mask & ADS::RegionBit(schema.Region)) ||
                    schema.CellOffset < previous_end ||
                    !SD::HasSchemaFlag(schema.Flags, SD::SchemaFlags::SEALED) ||
                    !SD::ValidateStortedRegionSchema(
                        schema, 
                        profile.CellCapacity,
                        profile.BatchCapacity
                    ) ||
                    !ir.Accept(schema)
                ) 
                {
                    return false;
                }

                mask = static_cast<uint16_t>(mask | ADS::RegionBit(schema.Region));
                previous_end = uint64_t{schema.CellOffset} + schema.CellCount;
            }

            if ((mask != UNSIGNED_ZERO && mask != profile.RegionMask))
            {
                return false;
            }
        }
        return ValidateModelRelations_(assignments);
    }

}
