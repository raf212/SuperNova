// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    using UpdateBlock = ComputerDetail::ParameterUpdateKernels::Block;
    using AdamCoefficients = ComputerDetail::AdamCoefficients;
    using ParamKarnels = ComputerDetail::ParameterUpdateKernels;

    void ValidateOptimizer(const OptimizerDense& settings);

    class ParameterUpdate final
    {        
        const OptimizerDense& Settings_;
        AdamCoefficients Global_{};
        AdamCoefficients Coefficients(uint64_t age) const;

    public:
        ParameterUpdate(const OptimizerDense& settings, uint64_t step);
        void Apply(ParamKarnels& karnels, std::span<const UpdateBlock> block) const;
        void Apply(Math& math, ParamKarnels& karnels, Tensor weight, const Tensor& gradiant, Tensor first = {},
            Tensor second = {}, std::span<const uint64_t> ages = {}) const;
    };

    class Optimizer final
    {
        struct Moments final
        {
            Tensor First;
            Tensor Second;
            std::vector<uint64_t> Ages;
        };

        OptimizerDense Settings_;
        uint64_t Step_{};
        std::vector<MomentImageDense<float>> Restore_;
        std::vector<Moments> Regions_;
        std::vector<UpdateBlock> Blocks_;
        std::vector<Tensor> GradientOwners_;

    public:
        explicit Optimizer(OptimizerDense settings, const TrainingCheckpointDense_t<float>* restore);
        void Apply (const DensePass& pass, const Layout& layout, std::span<const uint32_t> parameter_ids,
            std::span<const Tensor> gradiants, Memory& memory, Math& math, ParamKarnels& karnels);
        void Capture(TrainingCheckpointDense_t<float>& checkpoiunt, Memory& memory) const;
        uint64_t Step() const noexcept {return Step_;}
    };

}