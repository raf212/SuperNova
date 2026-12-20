// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph::HiddenFinalizer
{
    SlotClaim::~SlotClaim()
    {
        if (!Owner_) return;
        GMI::ModelSessionClaims& claims = Owner_->DisposableFCache___.ModelClaims_;
        std::lock_guard lock(claims.Mutex);
        for (const uint32_t s : Slots_) claims.Slots.erase(s);
        claims.ActiveCount.fetch_sub(1, std::memory_order_release);
    }
}


namespace BidirectionalInMemGraph {

    APCFinilizer::SlotClaim APCFinilizer::ClaimModelSlots(
        GMI::ModelId owner, std::span<const uint32_t> slots)
    {
        ExclusiveLease admission = ExecutionGate().TryMaintenance();
        if (!admission || ExecutionGate().IsPoisoned() || !IsFabricActive() ||
            !GMI::IsModelIdValid(owner) || owner > FabCache_->ModelDiaphragm_.ModelCount_ || slots.empty())
        {
            return {};
        }

        std::vector<uint32_t> claimed;
        claimed.reserve(slots.size());
        GMI::ModelSessionClaims& claims = DisposableFCache___.ModelClaims_;
        std::lock_guard lock(claims.Mutex);
        if (!IsFabricActive()) return {};
        const auto Rollback___ = [&] 
        {
            for (const uint32_t slot : claimed) claims.Slots.erase(slot);
        };
        try
        {
            for (const uint32_t slot : slots)
            {
                HAS::LifeCycleControl state{};
                if (slot >= FabCache_->CountOfAPC_ || AssignedModel_(slot) != owner ||
                    ReadAPCStateAtomically_(slot, state) != SeqLockedOperation::FOUND ||
                    state.State != StateOfAPC::LIVE || !claims.Slots.insert(slot).second)
                {
                    Rollback___();
                    return {};
                }
                claimed.push_back(slot);
            }
        }
        catch (...)
        {
            Rollback___();
            throw;
        }

        claims.ActiveCount.fetch_add(1, std::memory_order_release);
        return HiddenFinalizer::SlotClaim(*this, std::move(claimed));
    }
}