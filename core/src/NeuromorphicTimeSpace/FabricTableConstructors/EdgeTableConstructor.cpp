// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{
    using EdgeTableRange = ADS::RangeOfAPC;
    using EB = EdgeBuilder;
    using EdgeTableRowView = EB::EdgeTableRowView;

    EdgeTableRowView EdgeTableConstructor::EdgeTableRow_(FabricSegments edge_table, uint32_t row_slot) noexcept
    {
        EdgeTableRowView view{};
        const EdgeTableRange range = ReadAnEdgeTableRange_(edge_table, row_slot);
        if (!range.IsValid)
        {
            return view;
        }

        const uint32_t k = FabCache_->MaxDirectParentsPerAxis_;
        const uint64_t mask_words = EB::ParentMaskWordCount(k);

        EB::ParentMaskBlock* const mask_begin = std::launder(reinterpret_cast<EB::ParentMaskBlock*>(
            DisposableFCache___.SlabBasePtr_ + range.BeginIndex));
        EB::ParentRelation* const relations_begin = std::launder(reinterpret_cast<EB::ParentRelation*>(
            DisposableFCache___.SlabBasePtr_ + range.BeginIndex + mask_words
        ));

        view.Masks = EB::PMSpan(mask_begin, mask_words);
        view.Relations = EB::PRSpan(relations_begin, k);
        return view;
    }

    bool EdgeTableConstructor::ConstructEdgeTableBySlot_(FabricSegments edge_table, uint32_t slot) noexcept
    {
        const EdgeTableRange range = ReadAnEdgeTableRange_(edge_table, slot);
        if (!range.IsValid)
        {
            return false;
        }
        
        const uint32_t k = FabCache_->MaxDirectParentsPerAxis_;
        const uint32_t mask_words = EB::ParentMaskWordCount(k);

        EB::ParentMaskBlock* const mask_begin = reinterpret_cast<EB::ParentMaskBlock*>(
            DisposableFCache___.SlabBasePtr_ + range.BeginIndex
        );

        EB::ParentRelation* const relation_begin = reinterpret_cast<EB::ParentRelation*>(
            DisposableFCache___.SlabBasePtr_ + range.BeginIndex + mask_words
        );

        for (uint32_t i = 0; i < mask_words; i++)
        {
            std::construct_at(mask_begin + i, EB::ParentMaskBlock{});
        }

        for (uint32_t i = 0; i < k; i++)
        {
            std::construct_at(relation_begin + i, EB::ParentRelation{});
        }

        return true;
    }


    EdgeTableConstructor::EdgeTableRange
    EdgeTableConstructor::ReadAnEdgeTableRange_(
        FabricSegments edge_table,
        uint32_t row_slot) noexcept
    {
        EdgeTableRange range{};

        if (
            !FabCache_ || !FabCache_->HasRelationDomains() ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(edge_table) ||
            row_slot >= FabCache_->CountOfAPC_)
        {
            return range;
        }

        const uint64_t table_begin =
            edge_table == FabricSegments::VALUE_PARENT_EDGE_TABLE_H
                ? FabCache_->HorizontalEdgeBeginIdx_
                : FabCache_->VerticalEdgeBeginIdx_;

        range.BeginIndex = table_begin +
                           static_cast<uint64_t>(row_slot) * FabCache_->EdgeTableRecordWidth_;
        range.EndIndex = range.BeginIndex + FabCache_->EdgeTableRecordWidth_;
        range.IsValid = true;
        return range;
    }


    bool EdgeTableConstructor::InitializeEdgeTable_(
        FabricSegments edge_table) noexcept
    {
        if (!CoreOfFabricCoordinator::IsValidEdgeTable(edge_table))
        {
            return false;
        }

        for (uint32_t row_slot = 0u;
             row_slot < FabCache_->CountOfAPC_;
             ++row_slot)
        {
            if (!ConstructEdgeTableBySlot_(edge_table, row_slot))
            {
                return false;
            }
        }
        return true;
    }

    bool EdgeTableConstructor::ReadEdgeControl_(
        FabricSegments edge_table,
        uint32_t slot,
        EdgeBuilder::EdgeDomain domain,
        EdgeBuilder::EdgeData &edge) noexcept
    {
        edge = {};
        if (domain == EB::EdgeDomain::PARENT_RELATIONS)
        {
            HAS::ParentRowControl* const p_row_ptr = ParentRowControl_(edge_table, slot);
            if (!p_row_ptr)
            {
                return false;
            }
            
            const HAS::ParentRowControl value = std::atomic_ref<const HAS::ParentRowControl>(*p_row_ptr).load(std::memory_order_acquire);
            if (!HAS::ValidParentControl(value))
            {
                return false;
            }

            edge.TailLocator = EdgeBuilder::RELATION_NULL;
            edge.SeqLock = value.SeqLock;
            edge.Status = value.Status;
            edge.IsValid = true;
            return true;
        }


        HAS::ChildListControl* child_list_ptr = ChildListControl_(edge_table, slot);
        uint32_t* const tail_ptr = ChildTailPtr_(edge_table, slot);

        if (!child_list_ptr || !tail_ptr)
        {
            return false;
        }

        HAS::ChildListControl before = std::atomic_ref<const HAS::ChildListControl>(*child_list_ptr).load(std::memory_order_acquire);

        if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
        {
            edge.TailLocator = EdgeBuilder::RELATION_NULL;
            edge.SeqLock = before.SeqLockChild;
            edge.Status = before.Status;
            edge.IsValid = true;
            return true;
        }

        const uint32_t tail = std::atomic_ref<const uint32_t>(*tail_ptr).load(std::memory_order_relaxed);
        HAS::ChildListControl after = std::atomic_ref<const HAS::ChildListControl>(*child_list_ptr).load(std::memory_order_acquire);

        if (before != after)
        {
            edge.TailLocator = EdgeBuilder::RELATION_NULL;
            edge.SeqLock = after.SeqLockChild;
            edge.Status = EB::EdgeStatus::RESERVED;
            edge.IsValid = true;
            return true;
        }
        
        if (!HAS::ValidChildControl(before, tail))
        {
            return false;
        }
        
        edge.TailLocator = tail;
        edge.SeqLock = before.SeqLockChild;
        edge.Status = before.Status;
        edge.IsValid = true;
        return true;
    }

    bool EdgeTableConstructor::ReadChildDomainControl_(
        FabricSegments edge_table,
        uint32_t row_slot,
        EdgeBuilder::EdgeData &edge) noexcept
    {
        return ReadEdgeControl_(
            edge_table,
            row_slot,
            EdgeBuilder::EdgeDomain::CHILD_LIST,
            edge);
    }

    EdgeTableConstructor::SeqLockedOperation EdgeTableConstructor::ReadParentHandle_(
        FabricSegments edge_table,
        uint32_t slot,
        uint32_t relation_ordinal,
        EB::ParentIDGeneration& parent_handle,
        uint32_t max_tries
    ) noexcept
    {
        parent_handle = {};
        HAS::ParentRowControl* const control = ParentRowControl_(edge_table, slot);
        EB::PRSpan relations = EdgeRelationsPerSlot_(edge_table, slot);

        if (
            !control ||
            relations.size() != FabCache_->MaxDirectParentsPerAxis_ ||
            !EB::IsValidRelationOrdinal(relation_ordinal, FabCache_->MaxDirectParentsPerAxis_)
        )
        {
            return SeqLockedOperation::NONE;
        }

        for (uint32_t i = 0; i < max_tries; i++)
        {
            const HAS::ParentRowControl before = std::atomic_ref<const HAS::ParentRowControl>(*control).load(std::memory_order_acquire);

            if (!HAS::ValidParentControl(before))
            {
                return SeqLockedOperation::NONE;
            }

            if (before.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }
            
            if (before.Status != EdgeBuilder::EdgeStatus::LIVE)
            {
                return SeqLockedOperation::NONE;
            }

            const EB::ParentIDGeneration observed = std::atomic_ref<const EB::ParentIDGeneration>(relations[relation_ordinal].Parent).load(std::memory_order_relaxed);
            
            const HAS::ParentRowControl after = std::atomic_ref<const HAS::ParentRowControl>(*control).load(std::memory_order_acquire);

            if (before != after)
            {
                continue;
            }

            if (EB::IsParentEmpty(observed))
            {
                return SeqLockedOperation::NONE;
            }
            
            parent_handle = observed;
            return SeqLockedOperation::FOUND;
        }
        
        return SeqLockedOperation::RETRY;
    }

    EdgeTableConstructor::SeqLockedOperation EdgeTableConstructor::ReserveParentDomain_(
        FabricSegments edge_table,
        uint32_t slot,
        EdgeBuilder::EdgeStatus required_status,
        EdgeBuilder::EdgeData& before,
        uint32_t max_tries
    ) noexcept
    {
        HAS::ParentRowControl* const parent_row_ptr = ParentRowControl_(edge_table, slot);
        if (!parent_row_ptr)
        {
            return SeqLockedOperation::NONE;
        }
        
        std::atomic_ref<HAS::ParentRowControl> control(*parent_row_ptr);
        for (size_t i = 0; i < max_tries; i++)
        {
            HAS::ParentRowControl observed = control.load(std::memory_order_acquire);
            if (!HAS::ValidParentControl(observed))
            {
                return SeqLockedOperation::NONE; 
            }
            
            if (observed.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }

            if (observed.Status != required_status)
            {
                return SeqLockedOperation::NONE;
            }

            HAS::ParentRowControl desired = observed;
            desired.SeqLock = EB::NextSequence(observed.SeqLock);
            desired.Status = EB::EdgeStatus::RESERVED;
            if (control.compare_exchange_strong(
                observed, desired,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            ))
            {
                before.TailLocator = EB::RELATION_NULL;
                before.SeqLock = observed.SeqLock;
                before.Status = observed.Status;
                before.IsValid = true;
                return SeqLockedOperation::FOUND;
            }
        }
        return SeqLockedOperation::RETRY;
    }

    EdgeTableConstructor::SeqLockedOperation EdgeTableConstructor::ReserveChildDomain_(
        FabricSegments edge_table,
        uint32_t slot,
        EdgeBuilder::EdgeStatus required_status,
        EdgeBuilder::EdgeData& before,
        uint32_t max_tries
    ) noexcept
    {
        HAS::ChildListControl* const ptr  = ChildListControl_(edge_table, slot);
        uint32_t* const tail_ptr = ChildTailPtr_(edge_table, slot);
        if (!ptr || !tail_ptr)
        {
            return SeqLockedOperation::NONE;
        }
        
        std::atomic_ref<HAS::ChildListControl> control(*ptr);
        for (uint32_t i = 0; i < max_tries; i++)
        {
            HAS::ChildListControl observed = control.load(std::memory_order_acquire);
            const uint32_t observed_tail = std::atomic_ref<const uint32_t>(*tail_ptr).load(std::memory_order_relaxed);
            if (!HAS::ValidChildControl(observed, observed_tail))
            {
                return SeqLockedOperation::NONE;
            }
            
            if (observed.Status == EdgeBuilder::EdgeStatus::RESERVED)
            {
                continue;
            }

            if (observed.Status != required_status)
            {
                return SeqLockedOperation::NONE;
            }
            
            HAS::ChildListControl desired = observed;
            desired.SeqLockChild = EB::NextSequence(observed.SeqLockChild);
            desired.Status = EB::EdgeStatus::RESERVED;
            if (control.compare_exchange_strong(
                observed, desired,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            ))
            {
                before.TailLocator = std::atomic_ref<const uint32_t>(*tail_ptr).load(std::memory_order_acquire);
                before.SeqLock = observed.SeqLockChild;
                before.Status = observed.Status;
                before.IsValid = true;
                return SeqLockedOperation::FOUND;
            }
        }
        
        return SeqLockedOperation::RETRY;
    }

    EdgeTableConstructor::SeqLockedOperation EdgeTableConstructor::ReserveEdgeDomain_(
        FabricSegments edge_table,
        uint32_t slot,
        EdgeBuilder::EdgeDomain domain,
        EdgeBuilder::EdgeStatus required_status,
        EdgeBuilder::EdgeData &before,
        uint32_t max_tries) noexcept
    {
        before = {};
        if (
            !CoreOfFabricCoordinator::IsValidEdgeTable(edge_table) ||
            slot >= FabCache_->CountOfAPC_ ||
            max_tries == UNSIGNED_ZERO
        )
        {
            return SeqLockedOperation::NONE;
        }
        
        if (domain == EdgeBuilder::EdgeDomain::PARENT_RELATIONS)
        {
            return ReserveParentDomain_(edge_table, slot, required_status, before, max_tries);
        }
        
        return ReserveChildDomain_(edge_table, slot, required_status, before, max_tries);
    }

    void EdgeTableConstructor::StoreReservedParentHandle_(
        FabricSegments edge_table,
        uint32_t slot,
        uint32_t relation_ordinal,
        const EB::ParentIDGeneration& parent
    ) noexcept
    {
        EB::PRSpan relations = EdgeRelationsPerSlot_(edge_table, slot);
        std::atomic_ref<EB::ParentIDGeneration>(relations[relation_ordinal].Parent).store(parent, std::memory_order_relaxed);
    }

    void EdgeTableConstructor::StoreReservedSiblingLocators_(
        FabricSegments edge_table,
        uint32_t slot,
        uint32_t relation_ordinal,
        const EB::SiblingLinks& sibbling
    ) noexcept
    {
        EB::PRSpan relations = EdgeRelationsPerSlot_(edge_table, slot);
        std::atomic_ref<EB::SiblingLinks>(relations[relation_ordinal].Siblings).store(sibbling, std::memory_order_relaxed);
    }

    void EdgeTableConstructor::PublishReservedEdgeDomain_(
        FabricSegments edge_table,
        uint32_t row_slot,
        EdgeBuilder::EdgeDomain domain,
        const EdgeBuilder::EdgeData &before,
        uint32_t desired_tail,
        EdgeBuilder::EdgeStatus desired_status) noexcept
    {
        const uint32_t published_sequense = EB::NextSequence(EB::NextSequence(
            before.SeqLock
        ));

        auto PublishParentDomain___ = [&]() noexcept -> void
        {
            HAS::ParentRowControl* const ptr = ParentRowControl_(edge_table, row_slot);
            if (!ptr)
            {
                return;
            }
            HAS::ParentRowControl published{};
            published.SeqLock = published_sequense;
            published.Status = desired_status;
            std::atomic_ref<HAS::ParentRowControl>(*ptr).store(
                published,
                std::memory_order_release
            );
        };

        auto PublishChildDomain___ = [&]() noexcept -> void
        {
            HAS::ChildListControl* const ptr = ChildListControl_(edge_table, row_slot);
            uint32_t* const tail_ptr = ChildTailPtr_(edge_table, row_slot);
            if (!ptr || !tail_ptr)
            {
                return;
            }
            std::atomic_ref<uint32_t>(*tail_ptr).store(
                desired_tail,
                std::memory_order_relaxed
            );

            HAS::ChildListControl published{};
            published.SeqLockChild = published_sequense;
            published.Status = desired_status;
            
            std::atomic_ref<HAS::ChildListControl>(*ptr).store(
                published,
                std::memory_order_release
            );
        };

        if (domain == EB::EdgeDomain::PARENT_RELATIONS)
        {
            return PublishParentDomain___();
        }
        
        return PublishChildDomain___();
    }

    void EdgeTableConstructor::PublishReservedEdgeRow_(
        FabricSegments edge_table,
        uint32_t row_slot,
        const EdgeBuilder::EdgeData &before,
        uint32_t desired_tail,
        EdgeBuilder::EdgeStatus desired_status) noexcept
    {
        PublishReservedEdgeDomain_(
            edge_table,
            row_slot,
            EdgeBuilder::EdgeDomain::CHILD_LIST,
            before,
            desired_tail,
            desired_status);
    }

    bool EdgeTableConstructor::EmptyParentRelations_(FabricSegments domain, uint32_t slot) noexcept
    {
        const EB::PRSpan relations = EdgeRelationsPerSlot_(domain, slot);
        if (relations.size() != FabCache_->MaxDirectParentsPerAxis_) return false;
        return std::ranges::all_of(relations, [](const auto& relation) {
            const auto parent = std::atomic_ref<const EB::ParentIDGeneration>(relation.Parent).load(std::memory_order_relaxed);
            const auto links = std::atomic_ref<const EB::SiblingLinks>(relation.Siblings).load(std::memory_order_relaxed);
            return parent == EB::ParentIDGeneration{EB::RELATION_NULL, EB::RELATION_NULL} &&
                links == EB::SiblingLinks{EB::RELATION_NULL, EB::RELATION_NULL};
        });
    }

}