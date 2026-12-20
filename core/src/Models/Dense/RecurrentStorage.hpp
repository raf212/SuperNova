// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"
#include "Models/Dense/RecurrentTraining.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // Parameter coordinates are identified by family, layer and position within the full matrix. 
    // A region binding owns the corresponding generation pin.
    struct RecurrentParameterRegion final 
    {
        std::string Name;
        size_t Layer{}, Rows{}, Columns{};
        std::span<const float> Initial;
    };

    class RecurrentStorage final
    {
    public:
        using SlotClaim = HiddenFinalizer::SlotClaim;
        using OptPairU32 = std::optional<std::pair<uint32_t, uint32_t>>;
    private:
        std::shared_ptr<APCFinilizer> Fabric_;
        std::optional<SlotClaim> Claim_;
        std::vector<Tensor> Views_;
        std::vector<OptPairU32> Regions_;
        std::shared_ptr<ComputerDetail::RuntimeAcpp> Runtime_;
        std::unique_ptr<ComputerDetail::ResidentDeviceRegion<float>> Device_;
    
    public:
        RecurrentStorage(Memory& memory, ComputerDetail::DenseMathBackend backend,
            std::span<const RecurrentParameterRegion> parameters,
            std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model
        );

        static RecurrentFabricPlan Plan(std::span<const RecurrentParameterRegion> parameters, 
            GMI::ModelId instance, std::span<const uint32_t> slots);
        const std::vector<Tensor>& Views() const noexcept {return Views_;}
        const std::vector<OptPairU32>& Regions() const noexcept {return Regions_;}
        bool Healthy() const noexcept {return !Runtime_ || Runtime_->Healthy();}
    };
}