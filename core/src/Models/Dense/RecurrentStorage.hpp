// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // Parameter coordinates are identified by family, layer and position within the full matrix. 
    // A region binding owns the corresponding generation pin.
    struct RecurrentParameterRegion final 
    {
        std::string Name;
        size_t Layer{}, Rows{}, Columns{};
    };

    class RecurrentStorage final
    {
        using SlotClaim = HiddenFinalizer::SlotClaim;

        std::shared_ptr<APCFinilizer> Fabric_;
        std::optional<SlotClaim> Claim_;
        std::vector<Tensor> Views_;
        std::vector<std::optional<std::pair<uint32_t, uint32_t>>> Regions_;
        std::shared_ptr<ComputerDetail::RuntimeAcpp> Runtime_;
        std::unique_ptr<ComputerDetail::ResidentDeviceRegion<float>> Device_;
    
    public:
        RecurrentStorage(Memory& memory, ComputerDetail::DenseMathBackend backend,
            std::span<const RecurrentParameterRegion> parameters,
            std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model
        );
    };
}