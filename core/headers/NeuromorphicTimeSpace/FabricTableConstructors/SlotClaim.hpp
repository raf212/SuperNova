// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "NeuromorphicBiDAG.hpp"

namespace BidirectionalInMemGraph::HiddenFinalizer
{
    class APCFinilizer;

    class SlotClaim final 
    {
        friend class APCFinilizer;

        APCFinilizer* Owner_{};
        std::vector<uint32_t> Slots_;
        SlotClaim(APCFinilizer& owner, std::vector<uint32_t> slots) noexcept
            : Owner_(&owner), Slots_(std::move(slots))
        {}
    public:
        SlotClaim() = default;
        SlotClaim(const SlotClaim&) = delete;
        SlotClaim& operator = (const SlotClaim&) = delete;
        SlotClaim(SlotClaim&& other) noexcept :
            Owner_(std::exchange(other.Owner_, nullptr)), Slots_(std::move(other.Slots_))
        {}
        SlotClaim& operator=(SlotClaim&&) = delete;
        ~SlotClaim();
        explicit operator bool() const noexcept {return Owner_ != nullptr;}
    };

    enum class SchemaChangeResult : uint8_t
    {
        Changed = 0,
        Busy = 1,
        Invalid = 2,
        Incompatible = 3
    };
    
}