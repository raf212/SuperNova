// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{
    using HAS = HandleOfAPCStatic;

    bool FabricToAPCLinker::BindExternalRawFabricBacking_(
        uint64_t* raw_cells_ptr,
        APCFinilizer* fabric_owner,
        uint64_t fabric_slot_idx,
        uint64_t* generation_cell,
        uint32_t expected_generation
    ) noexcept
    {
        if (
            !raw_cells_ptr ||
            !fabric_owner ||
            !ADS::ValidateSlotIdx(fabric_slot_idx) ||
            IsFabricBound_()
        )
        {
            return false;
        }
        const ADS::RangeOfAPC range_of_this_apc = fabric_owner->GetSegmentPoolRange(static_cast<uint32_t>(fabric_slot_idx));
        if (!range_of_this_apc.IsValid ||
            raw_cells_ptr != fabric_owner->ResolveCell_(range_of_this_apc.BeginIndex)) return false;

        SchemaOrchestrator::ConstRSSpan region_row = fabric_owner->MatrixViewRow(
            static_cast<uint32_t>(fabric_slot_idx)
        );

        if (region_row.empty())
        {
            return false;
        }

        APCCache_.APCSlotIdx_ = static_cast<uint32_t>(fabric_slot_idx);
        APCCache_.RawAPCBasePtr_ = reinterpret_cast<std::byte*>(raw_cells_ptr);
        APCCache_.FabricOwnerPtr_ = fabric_owner;
        APCCache_.GenerationCellPtr_ = generation_cell;
        APCCache_.CurrentGeneration_ = expected_generation;
        return true;
    }


    void FabricToAPCLinker::ReleseFabricBindingOnly_() noexcept
    {
        APCCache_ = ADS::CacheOfAPC{};
    }

    APCUseScope FabricToAPCLinker::AcquireAPCUse_() noexcept
    {
        if (!IsFabricBound_())
        {
            return APCUseScope{};
        }

        auto phase = APCCache_.FabricOwnerPtr_->ExecutionGate().TryRead(true);
        if (!phase || !APCCache_.FabricOwnerPtr_->IsFabricActive()) return {};

        std::atomic_ref<uint64_t> control(*APCCache_.GenerationCellPtr_);
        uint64_t observed = control.load(std::memory_order_acquire);

        for (;;)
        {
            const HandleOfAPCStatic::ControlValues current =
                HandleOfAPCStatic::ReadControlCell(observed);

            if (
                current.Closed ||
                current.Generation != APCCache_.CurrentGeneration_ ||
                !HandleOfAPCStatic::IsGenerationValid(current.Generation) ||
                current.ActiveAccess == UINT32_MAX
            )
            {
                return APCUseScope{};
            }

            HandleOfAPCStatic::ControlValues desired = current;
            ++desired.ActiveAccess;

            if (control.compare_exchange_weak(
                observed,
                HandleOfAPCStatic::MakeControlCell(desired),
                std::memory_order_acquire,
                std::memory_order_relaxed
            ))
            {
                return APCUseScope(APCCache_.GenerationCellPtr_, std::move(phase));
            }
        }
    }

    bool FabricToAPCLinker::IsActiveAPC() noexcept
    {
        if (!IsFabricBound_())
        {
            return false;
        }

        auto phase = APCCache_.FabricOwnerPtr_->ExecutionGate().TryTransientRead(true);
        if (!phase || !APCCache_.FabricOwnerPtr_->IsFabricActive()) return false;

        const uint64_t raw = std::atomic_ref<const uint64_t>(*APCCache_.GenerationCellPtr_).load(std::memory_order_acquire);

        return HandleOfAPCStatic::IsOpenGeneration(raw, APCCache_.CurrentGeneration_);
    }

    bool FabricToAPCLinker::IsFabricBound_() const noexcept
    {
        return APCCache_.FabricOwnerPtr_ != nullptr &&
            APCCache_.RawAPCBasePtr_ != nullptr && 
            APCCache_.GenerationCellPtr_ != nullptr &&
            ADS::ValidateSlotIdx(APCCache_.APCSlotIdx_) &&
            HandleOfAPCStatic::IsGenerationValid(APCCache_.CurrentGeneration_);
    }
}