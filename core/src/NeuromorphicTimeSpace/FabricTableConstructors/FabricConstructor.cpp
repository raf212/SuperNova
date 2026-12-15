// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{
    using HAS = HandleOfAPCStatic;
    using CFC = CoreOfFabricCoordinator;

    CFC::SlotLayoutRecord FabricConstructor::SlotLayout_(uint32_t slot) const noexcept
    {
        if (!FabCache_ || slot >= FabCache_->CountOfAPC_) return {};

        CFC::SlotLayoutRecord profile{};
        const uint64_t offset = FabCache_->SlotLayoutTableBegin() + (uint64_t{slot} * CFC::SLOT_LAYOUT_CELLS);
        std::memcpy(&profile, (DisposableFCache___.SlabBasePtr_ + offset), sizeof(profile));
        return profile;
    }

    ADS::RangeOfAPC FabricConstructor::GetSegmentPoolRange(uint32_t slot) noexcept
    {
        if (!FabCache_ || slot >= FabCache_->CountOfAPC_) return {};
        const CFC::SlotLayoutRecord profile = SlotLayout_(slot);
        const uint64_t availavle = FabCache_->SlabCellCount_ - FabCache_->SegmentPoolBegin_;
        if (profile.CellCapacity == 0 || profile.NumericalOffset > availavle ||
            profile.CellCapacity > (availavle - profile.NumericalOffset)) return {};
        const size_t begin = FabCache_->SegmentPoolBegin_ + profile.NumericalOffset;
        return {begin, (begin + profile.CellCapacity), true};
    }

    bool FabricConstructor::ReadAFabricU64Directly(
        size_t slab_index,
        uint64_t& return_value
    ) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return false;
        }
        return_value = *ResolveCell_(slab_index);
        return true;
    }

    bool FabricConstructor::AtomicallyLoadReadAUnit(
        size_t slab_index,
        uint64_t& return_value
    ) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return false;
        }
        std::atomic_ref<const uint64_t> fab_u64_ref(*ResolveCell_(slab_index));
        uint64_t desired_cell_raw = fab_u64_ref.load(std::memory_order_acquire);
        return_value = desired_cell_raw;
        return true;
    }

    void FabricConstructor::DirectlyStoreFabricUnit64(size_t slab_index, uint64_t fabric_unit) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return;
        }
        *ResolveCell_(slab_index) = fabric_unit;
    }

    void FabricConstructor::AtomicallyStoreU64Fab(
        size_t slab_index, uint64_t fabric_unit,
        std::memory_order mem_order
    ) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return;
        }
        std::atomic_ref<uint64_t> fab_u64_ref(*ResolveCell_(slab_index));
        fab_u64_ref.store(fabric_unit, mem_order);
    }

    bool FabricConstructor::CompareExchangeStrongFromFabric(
        size_t slab_index, 
        uint64_t& expected_packed_cell, 
        uint64_t desired_packed_cell,
        std::memory_order mem_order_success,
        std::memory_order mem_order_failure
    ) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return false;
        }
        std::atomic_ref<uint64_t> fab_u64_ref(*ResolveCell_(slab_index));
        return fab_u64_ref.compare_exchange_strong(expected_packed_cell, desired_packed_cell, mem_order_success, mem_order_failure);
    }

    bool FabricConstructor::CompareExchangeWeakInSlab(  
        size_t slab_index, 
        uint64_t& expected_packed_cell, 
        uint64_t desired_packed_cell,
        std::memory_order mem_order_success,
        std::memory_order mem_order_failure
    ) noexcept
    {
        if (!IsDesiredIndexValidInSLab(slab_index))
        {
            return false;
        }
        std::atomic_ref<uint64_t> fab_u64_ref(*ResolveCell_(slab_index));
        return fab_u64_ref.compare_exchange_weak(expected_packed_cell, desired_packed_cell, mem_order_success, mem_order_failure);
    }

    bool FabricConstructor::ForceNxLenMemCopy(
        size_t slab_starting_idx, 
        size_t number_of_cells, 
        const uint64_t* desired_units
    ) noexcept
    {
        if (
            !FabCache_ ||
            !desired_units ||
            number_of_cells == UNSIGNED_ZERO ||
            slab_starting_idx >= FabCache_->SlabCellCount_ ||
            number_of_cells > (FabCache_->SlabCellCount_ - slab_starting_idx)
        )
        {
            return false;
        }

        const size_t hot_end = FabCache_->SegmentPoolBegin_;
        const size_t hot_cells = slab_starting_idx < hot_end ?
            std::min(number_of_cells, (hot_end - slab_starting_idx)) : UNSIGNED_ZERO;
        
        if (hot_cells > UNSIGNED_ZERO) 
        {
            std::memcpy(
                (DisposableFCache___.SlabBasePtr_ + slab_starting_idx),
                desired_units,
                hot_cells * sizeof(uint64_t)
            );
        }

        if (hot_cells < number_of_cells) 
        {
            const size_t numerical_index = slab_starting_idx + hot_cells;
            std::memcpy(
                (NumericalBase_() + (numerical_index - hot_end)),
                (desired_units + hot_cells),
                ((number_of_cells - hot_cells) * sizeof(uint64_t))
            );
        }
        return true;
    }

    void FabricConstructor::RefreshNumericalBase_() noexcept
    {
        DisposableFCache___.StorageBasePtr_ = NumericalBacking__.DataPtr() ? 
            NumericalBacking__.DataPtr() :
            (DisposableFCache___.SlabBasePtr_ && FabCache_ ? (DisposableFCache___.SlabBasePtr_ + FabCache_->SegmentPoolBegin_) : nullptr);
    }

    uint64_t* FabricConstructor::ResolveCell_(uint64_t index) noexcept
    {
        if (
            !FabCache_ ||
            !DisposableFCache___.SlabBasePtr_ ||
            !NumericalBase_() ||
            index >= FabCache_->SlabCellCount_
        )
        {
            return nullptr;
        }

        return index < FabCache_->SegmentPoolBegin_ ? (DisposableFCache___.SlabBasePtr_ + index) :
            NumericalBase_() + (index - FabCache_->SegmentPoolBegin_);
    }

    constexpr bool FabricConstructor::IsCellStorageHot_(uint64_t index) noexcept
    {
        if (
            FabCache_ &&
            DisposableFCache___.SlabBasePtr_ &&
            index < FabCache_->SegmentPoolBegin_
        ) 
        {
            return true;
        }
        return false;
    }

    GMI::ModelAPC* FabricConstructor::ModelAPC_(uint32_t slot) noexcept
    {
        if (slot >= DisposableFCache___.SlotAssignments_.size() ||
            DisposableFCache___.SlotAssignments_[slot].Owner == GMI::NO_MODEL) return nullptr;
        const GMI::ModelIR ir = GMI::GetModelIR(*FabCache_, DisposableFCache___.SlabBasePtr_);
        return const_cast<GMI::ModelAPC*>(&ir.LayerAPCs[DisposableFCache___.SlotAssignments_[slot].RecordIndex]);
    }

    constexpr bool FabricConstructor::IsDesiredIndexValidInSLab(size_t desired_idx) noexcept
    {
        if (FabCache_ && DisposableFCache___.SlabBasePtr_ && desired_idx < FabCache_->SlabCellCount_)
        {
            return true;
        }
        return false;
    }

    bool FabricConstructor::HasModelStateOutsideSlab_() noexcept
    {
        std::lock_guard lock(DisposableFCache___.ModelClaims_.Mutex);
        return DisposableFCache___.ModelClaims_.ActiveCount.load(std::memory_order_relaxed) != 0 ||
            !DisposableFCache___.DenseRoots_.empty();
    }

    bool FabricConstructor::IsSlotClaimed_(uint32_t slot) noexcept
    {
        if (DisposableFCache___.ModelClaims_.ActiveCount.load(std::memory_order_acquire) == 0) return false;
        std::lock_guard lock(DisposableFCache___.ModelClaims_.Mutex);
        return DisposableFCache___.ModelClaims_.Slots.contains(slot);
    }

    GMI::ModelId FabricConstructor::AssignedModel_(uint32_t slot)const noexcept
    {
        if (slot < DisposableFCache___.SlotAssignments_.size() &&
            DisposableFCache___.SlotAssignments_[slot].Owner != GMI::NO_MODEL)
        {
            return DisposableFCache___.SlotAssignments_[slot].Owner;
        }
        return SlotLayout_(slot).ReservedFor;
    }
}