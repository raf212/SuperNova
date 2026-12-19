// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "ExecutionGate.hpp"

namespace BidirectionalInMemGraph
{
    class AdaptivePackedCellContainer;
    class SlabToFabricConverterAndCordinator;
    class APCFinilizer;
    class Computer;
    namespace GMI::Dense
    {
        class DenseMutationEngine;
        class ModelGraphView;
    }
    
    //Static struct - Everything can be called statically
    struct APCDataStructure 
    {
        static constexpr uint32_t APC_INDEX_BOUND_SENTINAL = UINT32_MAX;
        static constexpr uint64_t MAX_SLAB_CELLS = UINT64_MAX;
        static constexpr size_t CACELINE_SIZE_IN_BYTES = 64u;
        static constexpr uint8_t DEFAULT_DIRECTED_PARENT_PER_AXIS = 8u;
        //Later transfer it to GHGF side.
        static constexpr uint8_t GHGF_MAX_DIRECTED_PARENT_PER_AXIS  = 64u;        

        struct RangeOfAPC
        {
            size_t BeginIndex = UNSIGNED_ZERO;
            size_t EndIndex = UNSIGNED_ZERO;
            bool IsValid = false;
        };

        struct CacheOfAPC
        {
            APCFinilizer* FabricOwnerPtr_{nullptr};
            std::byte* RawAPCBasePtr_{nullptr};
            uint32_t APCSlotIdx_{APCDataStructure::APC_INDEX_BOUND_SENTINAL};
            uint64_t* GenerationCellPtr_{nullptr};
            uint32_t CurrentGeneration_{UNSIGNED_ZERO};
        };

        static constexpr uint8_t CountOfMacroColumn() noexcept
        {
            return static_cast<uint8_t>(MacroColumnOfAPC::FREE_SLOT) - static_cast<uint8_t>(MacroColumnOfAPC::BOTTOM_UP_SLOT) + 1;
        }

        static constexpr uint16_t RegionBit(MacroColumnOfAPC column) noexcept
        {
            return static_cast<uint16_t>(uint16_t{1u} << static_cast<uint16_t>(column));
        }

        static constexpr uint16_t ValidRegionMask() noexcept
        {
            return static_cast<uint16_t>((uint16_t{1u} << CountOfMacroColumn()) - 1u);
        }

        static constexpr std::optional<uint8_t> CompactRegionIndex(
            uint16_t active_mask,
            MacroColumnOfAPC column
        ) noexcept
        {
            if (
                (active_mask & RegionBit(column)) == UNSIGNED_ZERO ||
                (active_mask & static_cast<uint16_t>(~ValidRegionMask())) != UNSIGNED_ZERO
            )
            {
                return std::nullopt;
            }

            const uint16_t lower = static_cast<uint16_t>(active_mask & static_cast<uint16_t>(RegionBit(column) - 1u));
            return static_cast<uint8_t>(std::popcount(lower));
        }
        static constexpr bool IsValidEven64(uint64_t value) noexcept{return (value & 1u) == UNSIGNED_ZERO;}
        static constexpr bool ValidateSlotIdx(uint64_t index) noexcept {return index < APC_INDEX_BOUND_SENTINAL;}
        static constexpr bool IsValidFabricUnit(uint64_t index) noexcept {return index < FABRIC_CELL_SENTINAL;}
        static constexpr bool IsCapacityOfAPCValid(uint64_t capacity) noexcept
        {
            return capacity >= MINIMUM_APC_CELL_COUNT &&
                ValidateSlotIdx(capacity);
        }
    };
    using ADS = APCDataStructure;


    //Static struct
    struct DescriptionOfAPC 
    {
        struct SeqLockAndStateStruct
        {
            uint32_t SeqLock = UINT32_MAX;
            StateOfAPC StateOfTheAPC = StateOfAPC::RETIRED;
            bool IsValid = false;
        };

        static_assert(sizeof(SeqLockAndStateStruct) <= sizeof(uint64_t));

        static constexpr bool IsTransitionStateLeagal(StateOfAPC current_state, StateOfAPC desired_state) noexcept
        {
            return (current_state == StateOfAPC::FREE && desired_state == StateOfAPC::RESERVED) ||
                (current_state == StateOfAPC::RESERVED && desired_state == StateOfAPC::FREE) ||
                (current_state == StateOfAPC::RESERVED && desired_state == StateOfAPC::LIVE) ||
                (current_state == StateOfAPC::LIVE && desired_state == StateOfAPC::RESERVED) ||
                (current_state == StateOfAPC::RESERVED && desired_state == StateOfAPC::RETIRED) ||
                (current_state == StateOfAPC::RETIRED && desired_state == StateOfAPC::RESERVED) ||
                (current_state == StateOfAPC::LIVE && desired_state == StateOfAPC::HAULTED) ||
                (current_state == StateOfAPC::HAULTED && desired_state == StateOfAPC::LIVE);
                
        }

    };

    class APCUseScope final
    {
        friend class FabricToAPCLinker;
    private:
        uint64_t* ControlCell_{nullptr};
        ReadLease Phase_{};
        explicit APCUseScope(uint64_t* control_cell, ReadLease phase) noexcept
            : ControlCell_(control_cell), Phase_(std::move(phase))
        {}
    
    public:
        APCUseScope() noexcept = default;

        APCUseScope(const APCUseScope&) = delete;
        APCUseScope& operator = (const APCUseScope&) = delete;

        APCUseScope(APCUseScope&& other) noexcept
            :ControlCell_(std::exchange(other.ControlCell_, nullptr)), Phase_(std::move(other.Phase_))
        {}

        APCUseScope& operator = (APCUseScope&& other) noexcept
        {
            if (this == &other)
            {
                return *this;
            }
            Release();
            ControlCell_ = std::exchange(other.ControlCell_, nullptr);
            Phase_ = std::move(other.Phase_);
            return *this;
        }

        ~APCUseScope() noexcept
        {
            Release();
        }

        explicit constexpr operator bool() const noexcept
        {
            return ControlCell_ != nullptr;
        }

        void Release() noexcept
        {
            if (!ControlCell_)
            {
                return;
            }
            std::atomic_ref<uint64_t>(*ControlCell_).fetch_sub(1u, std::memory_order_release);
            ControlCell_ = nullptr;
            Phase_.Reset();
        }
    };
    
}
