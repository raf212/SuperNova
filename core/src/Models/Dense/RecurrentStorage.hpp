// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"
#include "Models/Dense/RecurrentTraining.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // Parameter coordinates are identified by family, layer and position within the full matrix. 
    // A region binding owns the corresponding generation pin.
    template<class Scalar>
    struct BasicRecurrentParameterRegion final
    {
        std::string Name;
        size_t Layer{}, Rows{}, Columns{};
        std::span<const Scalar> Initial;
    };

    using RecurrentParameterRegion = BasicRecurrentParameterRegion<float>;

    template<class Scalar>
    class BasicRecurrentStorage final
    {
        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
    public:
        using SlotClaim = HiddenFinalizer::SlotClaim;
        using OptPairU32 = std::optional<std::pair<uint32_t, uint32_t>>;
    private:
        std::shared_ptr<APCFinilizer> Fabric_;
        std::optional<SlotClaim> Claim_;
        std::vector<Tensor> Views_;
        std::vector<OptPairU32> Regions_;
        std::shared_ptr<ComputerDetail::RuntimeAcpp> Runtime_;
        std::unique_ptr<ComputerDetail::ResidentDeviceRegion<Scalar>> Device_;
    
    public:
        BasicRecurrentStorage(Memory& memory, ComputerDetail::DenseMathBackend backend,
            std::span<const BasicRecurrentParameterRegion<Scalar>> parameters,
            std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model
        );

        static RecurrentFabricPlan Plan(std::span<const BasicRecurrentParameterRegion<Scalar>> parameters,
            GMI::ModelId instance, std::span<const uint32_t> slots);
        const std::vector<Tensor>& Views() const noexcept {return Views_;}
        const std::vector<OptPairU32>& Regions() const noexcept {return Regions_;}
        bool Healthy() const noexcept {return !Runtime_ || Runtime_->Healthy();}
    };
    using RecurrentStorage = BasicRecurrentStorage<float>;
}
