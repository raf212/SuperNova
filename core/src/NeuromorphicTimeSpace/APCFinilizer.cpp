// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{
    void APCFinilizer::NotifyExternalStructuralCommits(uint64_t count) noexcept
    {
        if (
            ExecutionGate().EpochOwnedByCaller() &&
            DisposableFCache___.TrackDAGRevision_.load(std::memory_order_relaxed)
        ) 
        {
            DisposableFCache___.SealedDAGRevision_.fetch_add(count, std::memory_order_release);
        }
    }

    bool APCFinilizer::OpenAPC(uint32_t slot, uint32_t generation, AdaptivePackedCellContainer& apc) noexcept
    {
        APCUseScope use;
        return GetExistingAPC_(slot, apc, use, generation);
    }


    bool APCFinilizer::BindExistingAPCSnapshot_(
        uint32_t slot,
        AdaptivePackedCellContainer& apc,
        std::optional<uint32_t> expected_generation 
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission) return false;

        if (
            !IsFabricActive() ||
            slot >= FabCache_->CountOfAPC_ ||
            apc.IsFabricBound_() ||
            (
                expected_generation.has_value() &&
                !HandleOfAPCStatic::IsGenerationValid(
                    expected_generation.value()
                )
            )
        )
        {
            return false;
        }

        uint64_t * const generation_cell = DisposableFCache___.SlabBasePtr_ + FabCache_->HandleTableBeginIndex_ + HandleOfAPCStatic::CellOffset(slot);
        const HandleOfAPCStatic::ControlValues control = HandleOfAPCStatic::ReadControlCell(
            std::atomic_ref<const uint64_t>(*generation_cell).load(std::memory_order_acquire)
        );
        if (
            control.Closed ||
            !HandleOfAPCStatic::IsGenerationValid(control.Generation) ||
            (
                expected_generation.has_value() &&
                control.Generation != expected_generation.value()
            )
        )
        {
            return false;
        }
        const ADS::RangeOfAPC range = GetSegmentPoolRange(slot);
        if (!range.IsValid) return false;
        apc.APCCache_.FabricOwnerPtr_ = this;
        apc.APCCache_.RawAPCBasePtr_ = reinterpret_cast<std::byte*>(ResolveCell_(range.BeginIndex));
        apc.APCCache_.APCSlotIdx_ = slot;
        apc.APCCache_.GenerationCellPtr_ = generation_cell;
        apc.APCCache_.CurrentGeneration_ = control.Generation;
        return true;
    }



    bool APCFinilizer::GetExistingAPC_(
        uint32_t slot,
        AdaptivePackedCellContainer& apc,
        APCUseScope& apc_use,
        std::optional<uint32_t> expected_generation
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission) return false;

        if (!IsFabricActive() || apc_use)
        {
            return false;
        }

        if (!BindExistingAPCSnapshot_(slot, apc, expected_generation))
        {
            return false;
        }

        APCUseScope acquired_use = apc.AcquireAPCUse_();
        if (!acquired_use)
        {
            apc.ReleseFabricBindingOnly_();
            return false;
        }

        apc_use = std::move(acquired_use);
        return true;
    }
    

    APCFinilizer::SeqLockedOperation APCFinilizer::ResolveChildLocator_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t locator,
        AdaptivePackedCellContainer& child
    ) noexcept
    {
        child = AdaptivePackedCellContainer{};

        if (
            parent_slot >= FabCache_->CountOfAPC_ ||
            !HandleOfAPCStatic::IsGenerationValid(parent_generation) ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(edge_table) ||
            !EdgeBuilder::IsValidRelationLocator(
                locator,
                static_cast<uint32_t>(FabCache_->CountOfAPC_),
                FabCache_->MaxDirectParentsPerAxis_
            )
        )
        {
            return SeqLockedOperation::NONE;
        }

        return BindExistingAPCSnapshot_(
            EdgeBuilder::RelationSlot(locator, FabCache_->MaxDirectParentsPerAxis_),
            child
        )
            ? SeqLockedOperation::FOUND
            : SeqLockedOperation::NONE;
    }


    AdaptivePackedCellContainer APCFinilizer::FindParent_(
        uint32_t child_slot,
        uint32_t child_generation,
        FabricSegments edge_table,
        uint32_t relation_ordinal,
        FabricToAPCLinker::RelationOparation* result_ptr,
        uint32_t max_tries
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission || !IsFabricActive()) return {};

        FabricToAPCLinker::RelationOparation result{};
        AdaptivePackedCellContainer parent{};
        if (
            child_slot >= FabCache_->CountOfAPC_ ||
            !HandleOfAPCStatic::IsGenerationValid(child_generation) ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(edge_table) ||
            !EdgeBuilder::IsValidRelationOrdinal(
                relation_ordinal,
                FabCache_->MaxDirectParentsPerAxis_
            )
        )
        {
            return parent;
        }

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt)
        {
            if (!IsOpenAPCGeneration_(child_slot, child_generation))
            {
                return {};
            }

            EB::ParentIDGeneration parent_handle{};
            const SeqLockedOperation read = ReadParentHandle_(
                edge_table,
                child_slot,
                relation_ordinal,
                parent_handle,
                1u
            );
            if (read == SeqLockedOperation::RETRY)
            {
                continue;
            }
            if (read != SeqLockedOperation::FOUND)
            {
                return {};
            }

            parent = {};
            if (
                !BindExistingAPCSnapshot_(
                    parent_handle.Slot,
                    parent,
                    parent_handle.Generation
                ) ||
                !IsOpenAPCGeneration_(child_slot, child_generation)
            )
            {
                continue;
            }

            result.RelationLocator_ = EdgeBuilder::PackRelationLocator(
                child_slot,
                relation_ordinal,
                FabCache_->MaxDirectParentsPerAxis_
            );
            result.MutationOP_ = SeqLockedOperation::FOUND;
            if (result_ptr)
            {
                *result_ptr = std::move(result);
            }
            return parent;
        }

        result.MutationOP_ = SeqLockedOperation::RETRY;
        if (result_ptr)
        {
            *result_ptr = std::move(result);
        }
        return {};
    }

    AdaptivePackedCellContainer APCFinilizer::FindFirstChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        FabricToAPCLinker::RelationOparation* result_ptr,
        uint32_t max_tries
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission || !IsFabricActive()) return {};

        FabricToAPCLinker::RelationOparation result{};
        const EB::ParentIDGeneration expected_parent {parent_generation, parent_slot};

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt)
        {
            if (!IsOpenAPCGeneration_(parent_slot, parent_generation))
            {
                return {};
            }
            EdgeBuilder::EdgeData before{};
            if (!ReadChildDomainControl_(edge_table, parent_slot, before))
            {
                return {};
            }
            if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }
            if (
                before.Status != EdgeBuilder::EdgeStatus::LIVE ||
                before.TailLocator == EdgeBuilder::RELATION_NULL
            )
            {
                return {};
            }

            const uint32_t tail = before.TailLocator;
            EB::ParentIDGeneration tail_parent{};
            const SeqLockedOperation owner_read = ReadParentHandle_(
                edge_table,
                EdgeBuilder::RelationSlot(tail, FabCache_->MaxDirectParentsPerAxis_),
                EdgeBuilder::RelationOrdinal(tail, FabCache_->MaxDirectParentsPerAxis_),
                tail_parent,
                1u
            );
            if (owner_read == SeqLockedOperation::RETRY)
            {
                continue;
            }
            if (owner_read != SeqLockedOperation::FOUND ||
                tail_parent != expected_parent)
            {
                return {};
            }

            const std::span<EdgeBuilder::ParentRelation> tail_row = EdgeRelationsPerSlot_(
                edge_table, 
                EdgeBuilder::RelationSlot(tail, FabCache_->MaxDirectParentsPerAxis_)
            );
            const EB::SiblingLinks sibling_raw = std::atomic_ref<const EB::SiblingLinks>(tail_row[EdgeBuilder::RelationOrdinal(tail, FabCache_->MaxDirectParentsPerAxis_)].Siblings).load(std::memory_order_relaxed);
            const uint32_t first = sibling_raw.Next;

            AdaptivePackedCellContainer child{};
            if (
                !EdgeBuilder::IsValidRelationLocator(
                    first,
                    static_cast<uint32_t>(FabCache_->CountOfAPC_),
                    FabCache_->MaxDirectParentsPerAxis_
                ) ||
                ResolveChildLocator_(
                    parent_slot,
                    parent_generation,
                    edge_table,
                    first,
                    child
                ) != SeqLockedOperation::FOUND
            )
            {
                return {};
            }

            EdgeBuilder::EdgeData after{};
            if (
                !ReadChildDomainControl_(edge_table, parent_slot, after) ||
                !SameHeader_(before, after) ||
                !IsOpenAPCGeneration_(parent_slot, parent_generation)
            )
            {
                continue;
            }

            result.RelationLocator_ = first;
            result.MutationOP_ = SeqLockedOperation::FOUND;
            if (result_ptr)
            {
                *result_ptr = std::move(result);
            }
            return child;
        }

        result.MutationOP_ = SeqLockedOperation::RETRY;
        if (result_ptr)
        {
            *result_ptr = std::move(result);
        }
        return {};
    }

    AdaptivePackedCellContainer APCFinilizer::FindLastChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        FabricToAPCLinker::RelationOparation* result_ptr,
        uint32_t max_tries
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission || !IsFabricActive()) return {};

        FabricToAPCLinker::RelationOparation result{};
        const EB::ParentIDGeneration expected_parent {parent_generation, parent_slot};


        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt)
        {
            if (!IsOpenAPCGeneration_(parent_slot, parent_generation))
            {
                return {};
            }
            EdgeBuilder::EdgeData before{};
            if (!ReadChildDomainControl_(edge_table, parent_slot, before))
            {
                return {};
            }
            if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }
            if (
                before.Status != EdgeBuilder::EdgeStatus::LIVE ||
                before.TailLocator == EdgeBuilder::RELATION_NULL
            )
            {
                return {};
            }

            EB::ParentIDGeneration owner{};
            const uint32_t tail = before.TailLocator;
            const SeqLockedOperation owner_read = ReadParentHandle_(
                edge_table,
                EdgeBuilder::RelationSlot(tail, FabCache_->MaxDirectParentsPerAxis_),
                EdgeBuilder::RelationOrdinal(tail, FabCache_->MaxDirectParentsPerAxis_),
                owner,
                1u
            );
            if (owner_read == SeqLockedOperation::RETRY)
            {
                continue;
            }
            if (owner_read != SeqLockedOperation::FOUND || owner != expected_parent)
            {
                return {};
            }

            AdaptivePackedCellContainer child{};
            if (ResolveChildLocator_(
                parent_slot,
                parent_generation,
                edge_table,
                tail,
                child
            ) != SeqLockedOperation::FOUND)
            {
                return {};
            }

            EdgeBuilder::EdgeData after{};
            if (
                !ReadChildDomainControl_(edge_table, parent_slot, after) ||
                !SameHeader_(before, after) ||
                !IsOpenAPCGeneration_(parent_slot, parent_generation)
            )
            {
                continue;
            }

            result.RelationLocator_ = tail;
            result.MutationOP_ = SeqLockedOperation::FOUND;
            if (result_ptr)
            {
                *result_ptr = std::move(result);
            }
            return child;
        }

        result.MutationOP_ = SeqLockedOperation::RETRY;
        if (result_ptr)
        {
            *result_ptr = std::move(result);
        }
        return {};
    }

    AdaptivePackedCellContainer APCFinilizer::FindNextChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t current_relation_locator,
        FabricToAPCLinker::RelationOparation* result_ptr,
        uint32_t max_tries
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission || !IsFabricActive()) return {};

        FabricToAPCLinker::RelationOparation result{};
        if (!EdgeBuilder::IsValidRelationLocator(
            current_relation_locator,
            static_cast<uint32_t>(FabCache_->CountOfAPC_),
            FabCache_->MaxDirectParentsPerAxis_
        ))
        {
            return {};
        }
        const EB::ParentIDGeneration expected_parent {parent_generation, parent_slot};


        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt)
        {
            if (!IsOpenAPCGeneration_(parent_slot, parent_generation))
            {
                return {};
            }
            EdgeBuilder::EdgeData before{};
            if (!ReadChildDomainControl_(edge_table, parent_slot, before))
            {
                return {};
            }
            if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }
            if (
                before.Status != EdgeBuilder::EdgeStatus::LIVE ||
                before.TailLocator == EdgeBuilder::RELATION_NULL
            )
            {
                return {};
            }

            EB::ParentIDGeneration owner{};
            const SeqLockedOperation owner_read = ReadParentHandle_(
                edge_table,
                EdgeBuilder::RelationSlot(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_),
                EdgeBuilder::RelationOrdinal(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_),
                owner,
                1u
            );
            if (owner_read == SeqLockedOperation::RETRY)
            {
                continue;
            }
            if (owner_read != SeqLockedOperation::FOUND || owner != expected_parent)
            {
                return {};
            }

            if (current_relation_locator == before.TailLocator)
            {
                EdgeBuilder::EdgeData after{};
                if (
                    ReadChildDomainControl_(edge_table, parent_slot, after) &&
                    SameHeader_(before, after) &&
                    IsOpenAPCGeneration_(parent_slot, parent_generation)
                )
                {
                    return {};
                }
                continue;
            }

            const std::span<EdgeBuilder::ParentRelation> row = EdgeRelationsPerSlot_(
                edge_table,
                EdgeBuilder::RelationSlot(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_)
            );
            const EB::SiblingLinks sibling_raw = std::atomic_ref<const EB::SiblingLinks>(row[EdgeBuilder::RelationOrdinal(
                current_relation_locator, FabCache_->MaxDirectParentsPerAxis_
            )].Siblings).load(std::memory_order_relaxed);

            const uint32_t next = sibling_raw.Next;

            AdaptivePackedCellContainer child{};
            if (
                !EdgeBuilder::IsValidRelationLocator(
                    next,
                    static_cast<uint32_t>(FabCache_->CountOfAPC_),
                    FabCache_->MaxDirectParentsPerAxis_
                ) ||
                ResolveChildLocator_(
                    parent_slot,
                    parent_generation,
                    edge_table,
                    next,
                    child
                ) != SeqLockedOperation::FOUND
            )
            {
                return {};
            }

            EdgeBuilder::EdgeData after{};
            if (
                !ReadChildDomainControl_(edge_table, parent_slot, after) ||
                !SameHeader_(before, after) ||
                !IsOpenAPCGeneration_(parent_slot, parent_generation)
            )
            {
                continue;
            }

            result.RelationLocator_ = next;
            result.MutationOP_ = SeqLockedOperation::FOUND;
            if (result_ptr)
            {
                *result_ptr = std::move(result);
            }
            return child;
        }

        result.MutationOP_ = SeqLockedOperation::RETRY;
        if (result_ptr)
        {
            *result_ptr = std::move(result);
        }
        return {};
    }

    AdaptivePackedCellContainer APCFinilizer::FindPreviousChild_(
        uint32_t parent_slot,
        uint32_t parent_generation,
        FabricSegments edge_table,
        uint32_t current_relation_locator,
        FabricToAPCLinker::RelationOparation* result_ptr,
        uint32_t max_tries
    ) noexcept
    {
        ReadLease admission = ExecutionGate().TryTransientRead(true);
        if (!admission || !IsFabricActive()) return {};

        FabricToAPCLinker::RelationOparation result{};
        if (!EdgeBuilder::IsValidRelationLocator(
            current_relation_locator,
            static_cast<uint32_t>(FabCache_->CountOfAPC_),
            FabCache_->MaxDirectParentsPerAxis_
        ))
        {
            return {};
        }

        const EB::ParentIDGeneration expected_parent {parent_generation, parent_slot};

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt)
        {
            if (!IsOpenAPCGeneration_(parent_slot, parent_generation))
            {
                return {};
            }
            EdgeBuilder::EdgeData before{};
            if (!ReadChildDomainControl_(edge_table, parent_slot, before))
            {
                return {};
            }
            if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }
            if (
                before.Status != EdgeBuilder::EdgeStatus::LIVE ||
                before.TailLocator == EdgeBuilder::RELATION_NULL
            )
            {
                return {};
            }

            EB::ParentIDGeneration owner{};
            const SeqLockedOperation owner_read = ReadParentHandle_(
                edge_table,
                EdgeBuilder::RelationSlot(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_),
                EdgeBuilder::RelationOrdinal(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_),
                owner,
                1u
            );
            if (owner_read == SeqLockedOperation::RETRY)
            {
                continue;
            }
            if (owner_read != SeqLockedOperation::FOUND || owner != expected_parent)
            {
                return {};
            }

            const EB::PRSpan row = EdgeRelationsPerSlot_(
                edge_table,
                EdgeBuilder::RelationSlot(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_)
            );
            const EB::SiblingLinks sibling_raw = std::atomic_ref<const EB::SiblingLinks>(
                row[EdgeBuilder::RelationOrdinal(current_relation_locator, FabCache_->MaxDirectParentsPerAxis_)]
                    .Siblings
            ).load(std::memory_order_relaxed);
            const uint32_t previous = sibling_raw.Previous;

            if (previous == before.TailLocator)
            {
                EdgeBuilder::EdgeData after{};
                if (
                    ReadChildDomainControl_(edge_table, parent_slot, after) &&
                    SameHeader_(before, after) &&
                    IsOpenAPCGeneration_(parent_slot, parent_generation)
                )
                {
                    return {};
                }
                continue;
            }

            AdaptivePackedCellContainer child{};
            if (
                !EdgeBuilder::IsValidRelationLocator(
                    previous,
                    static_cast<uint32_t>(FabCache_->CountOfAPC_),
                    FabCache_->MaxDirectParentsPerAxis_
                ) ||
                ResolveChildLocator_(
                    parent_slot,
                    parent_generation,
                    edge_table,
                    previous,
                    child
                ) != SeqLockedOperation::FOUND
            )
            {
                return {};
            }

            EdgeBuilder::EdgeData after{};
            if (
                !ReadChildDomainControl_(edge_table, parent_slot, after) ||
                !SameHeader_(before, after) ||
                !IsOpenAPCGeneration_(parent_slot, parent_generation)
            )
            {
                continue;
            }

            result.RelationLocator_ = previous;
            result.MutationOP_ = SeqLockedOperation::FOUND;
            if (result_ptr)
            {
                *result_ptr = std::move(result);
            }
            return child;
        }

        result.MutationOP_ = SeqLockedOperation::RETRY;
        if (result_ptr)
        {
            *result_ptr = std::move(result);
        }
        return {};
    }

    bool APCFinilizer::CreateAPC(
        AdaptivePackedCellContainer& desired_apc,
        const SD::RegionSchemaTable& region_schemas,
        uint32_t internal_max_tries,
        bool override_table
    ) noexcept
    {
        ReadLease phase = ExecutionGate().TryTransientRead();
        if (!phase) return false;

        if (!IsFabricActive() || desired_apc.IsFabricBound_())
        {
            return false;
        }

        const std::optional<uint32_t> slot_new = GetASlotForNewAPCLink();
        if (!slot_new.has_value())
        {
            return false;
        }
        return CreateAPCFromReserved_(*slot_new, desired_apc, region_schemas, internal_max_tries, override_table);
    }

    APCFinilizer::ReservedAPCResult APCFinilizer::OpenReservedAPC(GMI::ModelId owner, AdaptivePackedCellContainer& apc,
        uint32_t slot, const SD::RegionSchemaTable& schema) noexcept
    {
        ReadLease phase = ExecutionGate().TryTransientRead();
        if (!phase) return ReservedAPCResult::Busy;
        if (!IsFabricActive() || apc.IsFabricBound_() || !GMI::IsModelIdValid(owner) ||
            owner > FabCache_->ModelDiaphragm_.ModelCount_ ||
            SlotLayout_(slot).ReservedFor != owner ||
            std::ranges::any_of(schema, [&](const SD::RegionSchemaRecord& record) {
                return !SD::HasSchemaFlag(record.Flags, SD::SchemaFlags::REGION_DISABLED) &&
                    record.ModelInstance != owner;
            })) return ReservedAPCResult::Invalid;
        HAS::LifeCycleControl control{};
        if (ReadAPCStateAtomically_(slot, control) != SeqLockedOperation::FOUND ||
            control.State == StateOfAPC::RESERVED) return ReservedAPCResult::Busy;
        if (control.State == StateOfAPC::LIVE)  return ReservedAPCResult::Unavaliavle;
        if (control.State == StateOfAPC::FREE) 
        {
            if (SwitchDescriptionState(slot, StateOfAPC::RESERVED, StateOfAPC::FREE) != 
                SeqLockedOperation::FOUND) return ReservedAPCResult::Unavaliavle;
        }
        else if (control.State != StateOfAPC::RETIRED || !ReclaimRetiredSlotTemp_(slot))
        {
            return ReservedAPCResult::Unavaliavle;
        }
        return CreateAPCFromReserved_(slot, apc, schema, DEFAULT_MAX_TRIES, false) ?
            ReservedAPCResult::Opened : ReservedAPCResult::Failed;
    }

    bool APCFinilizer::RetireReservedAPC(GMI::ModelId owner, AdaptivePackedCellContainer &apc) noexcept
    {
        if (!GMI::IsModelIdValid(owner) || apc.APCCache_.FabricOwnerPtr_ != this || 
            !RetireAPC_(apc.APCCache_.APCSlotIdx_, apc.APCCache_.CurrentGeneration_, DEFAULT_MAX_TRIES, owner)
        ) 
        {
            return false;
        }
        apc.ReleseFabricBindingOnly_();
        return true;
    }

    APCFinilizer::SchemaChangeResult APCFinilizer::ReshapeReservedRegion(GMI::ModelId owner,
        uint32_t slot, uint32_t generation, MacroColumnOfAPC column, uint32_t rows, uint32_t columns) noexcept
    {
        ExclusiveLease admission = ExecutionGate().TryMaintenance();
        if (!admission) return SchemaChangeResult::Busy;
        if (!IsFabricActive() || ExecutionGate().IsPoisoned() || !GMI::IsModelIdValid(owner) ||
            slot >= FabCache_->CountOfAPC_ || SlotLayout_(slot).ReservedFor != owner)
        {
            return SchemaChangeResult::Invalid;
        }
        if (IsSlotClaimed_(slot)) return SchemaChangeResult::Busy;
        if (ModelAPC_(slot)) return SchemaChangeResult::Incompatible;
        AdaptivePackedCellContainer apc;
        APCUseScope scope;
        if (!GetExistingAPC_(slot, apc, scope, generation)) return SchemaChangeResult::Invalid;

        SD::RegionSchemaTable requested;
        SD::MakeDisabledSchemaTable(requested);
        bool found = false;
        for (const SD::RegionSchemaRecord& current : MatrixViewRow(slot))
        {
            SD::RegionSchemaRecord replacement = current;
            replacement.Flags = SD::SealedFlags(current.Flags);
            if (current.Region == column)
            {
                if (current.Protocol != SD::SchemaProtocols::PRIVATE_REGION ||
                    !SD::HasSchemaFlag(current.Flags, SD::SchemaFlags::ALLOW_QUICENT_SCHEMA_MUTATION) ||
                    uint64_t{rows} * columns != uint64_t{current.MatrixHeight} * current.MatrixWidth)
                {
                    return SchemaChangeResult::Incompatible;
                }
                replacement.MatrixHeight = rows;
                replacement.MatrixWidth = columns;
                found = true;
            }
            requested[static_cast<size_t>(replacement.Region)] = replacement;
        }
        if (!found) return SchemaChangeResult::Invalid;
        return PrepareMatrixViewRow_(slot, requested) ? SchemaChangeResult::Changed : SchemaChangeResult::Incompatible;
    }

namespace {
        constexpr std::array DOMAINS{FabricSegments::VALUE_PARENT_EDGE_TABLE_H, FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V};
        struct Reservation final
        {
            EdgeBuilder::EdgeData Parents{}, Children{};
            bool ParentsHeld{}, ChildHeld{};
        };
}

    bool APCFinilizer::CreateAPCFromReserved_(uint32_t slot, AdaptivePackedCellContainer &desired_apc, 
        const SD::RegionSchemaTable &region_schemas, uint32_t internal_max_tries, bool override_table) noexcept
    {
        using Domain = EdgeBuilder::EdgeDomain;

        std::array<Reservation, DOMAINS.size()> reservations{};
        bool descriptor_live = false;
        bool matrix_view_prepared = false;
        GMI::ModelAPC* assignment = nullptr;
        uint32_t previous_generation = 0;
        uint32_t previous_role = 0;

        const auto ReleaseDomains___ = [&](EdgeBuilder::EdgeStatus child_status) noexcept
        {
            for (size_t i = DOMAINS.size(); i-- > 0;) 
            {
                Reservation& row = reservations[i];
                if (row.ChildHeld) PublishReservedEdgeDomain_(DOMAINS[i], slot, Domain::CHILD_LIST, row.Children, 
                    row.Children.TailLocator, child_status);
                if (row.ParentsHeld) PublishReservedEdgeDomain_(DOMAINS[i], slot, Domain::PARENT_RELATIONS, row.Parents, 
                    EB::RELATION_NULL, EB::EdgeStatus::LIVE);
            }
        };

        const auto AbortCreation___ = [&]() noexcept
        {
            if (descriptor_live)
            {
                SwitchDescriptionState(
                    slot,
                    StateOfAPC::RESERVED,
                    StateOfAPC::LIVE,
                    internal_max_tries
                );
            }
            ReleaseDomains___(EdgeBuilder::EdgeStatus::FREE);
            if (matrix_view_prepared)
            {
                ClearMatrixViewRow_(slot);
            }
            if (assignment) 
            {
                std::atomic_ref<uint32_t>(assignment->Generation).store(previous_generation, 
                std::memory_order_release);
                std::atomic_ref<uint32_t>(assignment->Role).store(previous_role, std::memory_order_release);
            }
            SwitchDescriptionState(
                slot,
                StateOfAPC::FREE,
                StateOfAPC::RESERVED,
                internal_max_tries
            );
            desired_apc.ReleseFabricBindingOnly_();
        };

        uint64_t* const generation_cell = GetAPCGenerationPtr_(slot);
        if (!generation_cell)
        {
            AbortCreation___();
            return false;
        }
        const HandleOfAPCStatic::ControlValues control_values =
            HandleOfAPCStatic::ReadControlCell(
                std::atomic_ref<const uint64_t>(*generation_cell).load(
                    std::memory_order_acquire
                )
            );
        if (
            !control_values.Closed ||
            control_values.ActiveAccess != 0u ||
            !HandleOfAPCStatic::IsGenerationValid(control_values.Generation)
        )
        {
            AbortCreation___();
            return false;
        }

        if (
            NumericalBacking__.DataPtr() ||
            !FabCache_->HasDefaultRegionTable_ ||
            override_table ||
            control_values.Generation != HandleOfAPCStatic::FIRST_GENERATION
        )
        {
            const SD::RegionSchemaTable& schemas =
                FabCache_->HasDefaultRegionTable_ && !override_table
                    ? DisposableFCache___.DefaultRegionTable_
                    : region_schemas;
            if (!PrepareMatrixViewRow_(slot, schemas))
            {
                AbortCreation___();
                return false;
            }
            matrix_view_prepared = true;
            if (!InitializeRegionProtocolStorage_(slot))
            {
                AbortCreation___();
                return false;
            }
        }

        const ADS::RangeOfAPC range = GetSegmentPoolRange(slot);
        if (
            !range.IsValid ||
            !desired_apc.BindExternalRawFabricBacking_(
                ResolveCell_(range.BeginIndex),
                this,
                slot,
                generation_cell,
                control_values.Generation
            )
        )
        {
            AbortCreation___();
            return false;
        }

        const GMI::ModelId owner = AssignedModel_(slot);
        if (std::ranges::any_of(MatrixViewRow(slot), [&](const SD::RegionSchemaRecord& record) {
                return !SD::HasSchemaFlag(record.Flags, SD::SchemaFlags::REGION_DISABLED) &&
                    record.ModelInstance != owner;
            }))
        {
            AbortCreation___();
            return false;
        }

        for (size_t i = 0; i < DOMAINS.size(); i++) 
        {
            const FabricSegments domain = DOMAINS[i];
            if (!ParticipatesInRelationDomain(domain, slot)) continue;
            Reservation& row = reservations[i];
            row.ParentsHeld = ReserveEdgeDomain_(domain, slot, Domain::PARENT_RELATIONS, 
                EB::EdgeStatus::LIVE, row.Parents, internal_max_tries) == SeqLockedOperation::FOUND;
            row.ChildHeld = row.ParentsHeld && ReserveEdgeDomain_(domain, slot, Domain::CHILD_LIST, 
                EB::EdgeStatus::FREE, row.Children, internal_max_tries) == SeqLockedOperation::FOUND;
            if (!row.ChildHeld || row.Children.TailLocator != EB::RELATION_NULL ||
                !EmptyParentRelations_(domain, slot)) 
            {
                AbortCreation___();
                return false;
            }
        }

        assignment = ModelAPC_(slot);
        if (assignment) 
        {
            std::atomic_ref<uint32_t> generation(assignment->Generation);
            std::atomic_ref<uint32_t> role(assignment->Role);
            previous_generation = generation.load(std::memory_order_acquire);
            previous_role = role.load(std::memory_order_acquire);
            if (previous_generation != 0 && previous_generation != control_values.Generation) 
            {
                role.store(0, std::memory_order_release);
            }
            generation.store(control_values.Generation, std::memory_order_release);
        }

        if (
            SwitchDescriptionState(
                slot,
                StateOfAPC::LIVE,
                StateOfAPC::RESERVED,
                internal_max_tries
            ) != SeqLockedOperation::FOUND
        )
        {
            AbortCreation___();
            return false;
        }
        descriptor_live = true;

        if (!OpenAPCGeneration_(slot, control_values.Generation))
        {
            AbortCreation___();
            return false;
        }

        ReleaseDomains___(EdgeBuilder::EdgeStatus::LIVE);
        return true;
    }

    std::optional<uint32_t> APCFinilizer::GetASlotForNewAPCLink() noexcept
    {
        if (
            !DisposableFCache___.FabricInitialized_.load(std::memory_order_acquire) ||
            !DisposableFCache___.SlabBasePtr_ 
        )
        {
            return std::nullopt;
        }

        std::optional<uint32_t> maybe_First_free = ReadFirstFreeAPCIdx_();

        HAS::LifeCycleControl current{};

        if (maybe_First_free.has_value())
        {
            for (uint32_t description_idx = maybe_First_free.value(); description_idx < FabCache_->CountOfAPC_; description_idx++)
            {

                if (
                    SlotLayout_(description_idx).ReservedFor != GMI::NO_MODEL ||
                    ReadAPCStateAtomically_(description_idx, current) != SeqLockedOperation::FOUND ||
                    current.State != StateOfAPC::FREE
                ) continue;
                if (SwitchDescriptionState(description_idx, StateOfAPC::RESERVED, 
                    StateOfAPC::FREE) != SeqLockedOperation::FOUND) continue;
                uint32_t expected = maybe_First_free.value();
                UpdateFirstFreeIdx_(expected, description_idx);
                return description_idx;
            }
        }

        if (maybe_First_free.has_value())
        {
            uint32_t expected = maybe_First_free.value();
            UpdateFirstFreeIdx_(expected, ADS::APC_INDEX_BOUND_SENTINAL);
        }
        
        for (uint32_t slot = 0; slot < FabCache_->CountOfAPC_; slot++)
        {
            if (
                SlotLayout_(slot).ReservedFor == GMI::NO_MODEL &&
                ReadAPCStateAtomically_(slot, current) == SeqLockedOperation::FOUND &&
                current.State == StateOfAPC::RETIRED &&
                ReclaimRetiredSlotTemp_(slot)
            ) return slot;
        }
        return std::nullopt;
    }

    bool APCFinilizer::RetireAPC_(
        uint32_t slot,
        uint32_t generation,
        uint32_t max_tries,
        GMI::ModelId reserve_owner
    ) noexcept
    {
        ReadLease phase = ExecutionGate().TryTransientRead();
        if (!phase || !IsFabricActive() || IsSlotClaimed_(slot)) return false;

        if (
            slot >= FabCache_->CountOfAPC_ ||
            (SlotLayout_(slot).ReservedFor != reserve_owner) ||
            !HandleOfAPCStatic::IsGenerationValid(generation)
        )
        {
            return false;
        }

        if (!FabCache_->HasRelationDomains()) return CommitAPCRetirement_(slot, generation, max_tries);

        using Domain = EdgeBuilder::EdgeDomain;

        std::array<Reservation, DOMAINS.size()> reservations{};

        const auto ReleaseDomains___ = [&](EdgeBuilder::EdgeStatus child_status) noexcept
        {
            for (size_t i = DOMAINS.size(); i-- > 0;) 
            {
                Reservation& row = reservations[i];
                if (row.ChildHeld) PublishReservedEdgeDomain_(DOMAINS[i], slot, Domain::CHILD_LIST, row.Children, 
                    row.Children.TailLocator, child_status);
                if (row.ParentsHeld) PublishReservedEdgeDomain_(DOMAINS[i], slot, Domain::PARENT_RELATIONS, row.Parents, 
                    EB::RELATION_NULL, EB::EdgeStatus::LIVE);
            }
        };

        for (size_t i = 0; i < DOMAINS.size(); i++) 
        {
            const FabricSegments domain = DOMAINS[i];
            if (!ParticipatesInRelationDomain(domain, slot)) continue;
            Reservation& row = reservations[i];
            row.ParentsHeld = ReserveEdgeDomain_(domain, slot, Domain::PARENT_RELATIONS, 
                EB::EdgeStatus::LIVE, row.Parents, max_tries) == SeqLockedOperation::FOUND;
            row.ChildHeld = row.ParentsHeld && ReserveEdgeDomain_(domain, slot, Domain::CHILD_LIST, 
                EB::EdgeStatus::FREE, row.Children, max_tries) == SeqLockedOperation::FOUND;
            if (!row.ChildHeld || row.Children.TailLocator != EB::RELATION_NULL ||
                !EmptyParentRelations_(domain, slot)) 
            {
                ReleaseDomains___(EB::EdgeStatus::LIVE);
                return false;
            }
        }

        const bool retired = CommitAPCRetirement_(slot, generation, max_tries);
        ReleaseDomains___(retired ? EB::EdgeStatus::FREE : EB::EdgeStatus::LIVE);
        return retired;
    }
    
    bool APCFinilizer::ReclaimRetiredSlotTemp_(uint32_t slot) noexcept
    {
        if (slot >= FabCache_->CountOfAPC_)
        {
            return false;
        }

        const ADS::RangeOfAPC range = GetSegmentPoolRange(slot);
        if (!range.IsValid)
        {
            return false;
        }

        if (SwitchDescriptionState(
            slot,
            StateOfAPC::RESERVED,
            StateOfAPC::RETIRED,
            DEFAULT_MAX_TRIES
        ) != SeqLockedOperation::FOUND)
        {
            return false;
        }

        auto RestoreRetired___ = [&]() noexcept
        {
            SwitchDescriptionState(
                slot,
                StateOfAPC::RETIRED,
                StateOfAPC::RESERVED,
                DEFAULT_MAX_TRIES
            );
        };

        for (const FabricSegments domain : DOMAINS) 
        {
            if (!ParticipatesInRelationDomain(domain, slot)) continue;
            EB::EdgeData children{};
            if (!ReadChildDomainControl_(domain, slot, children) || 
                children.Status != EB::EdgeStatus::FREE || children.TailLocator != EB::RELATION_NULL ||
                !EmptyParentRelations_(domain, slot)
            ) 
            {
                RestoreRetired___();
                return false;
            }
        }

        uint32_t new_generation = 0u;
        if (!AdvanceClosedAPCGeneration_(slot, new_generation))
        {
            RestoreRetired___();
            return false;
        }

        std::fill_n(
            ResolveCell_(range.BeginIndex),
            range.EndIndex - range.BeginIndex,
            UNSIGNED_ZERO
        );

        return HandleOfAPCStatic::IsGenerationValid(new_generation);
    }

    bool APCFinilizer::CommitAPCRetirement_(uint32_t slot, uint32_t generation, uint32_t max_tries) noexcept
    {
        if (!CloseAPCGeneration_(slot, generation)) return false;
        if (SwitchDescriptionState(slot, StateOfAPC::RESERVED, 
            StateOfAPC::LIVE, max_tries) != SeqLockedOperation::FOUND) 
        {
            OpenAPCGeneration_(slot, generation);
            return false;
        }

        if (SwitchDescriptionState(slot, StateOfAPC::RETIRED, 
            StateOfAPC::RESERVED, max_tries) != SeqLockedOperation::FOUND) 
        {
            SwitchDescriptionState(slot, StateOfAPC::LIVE, StateOfAPC::RESERVED, max_tries);
            OpenAPCGeneration_(slot, generation);
            return false;
        }
        return true;
    }
}
