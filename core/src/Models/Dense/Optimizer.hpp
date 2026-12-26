// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    using UpdateBlock = ComputerDetail::BasicParameterUpdateKernels<float>::Block;
    using AdamCoefficients = ComputerDetail::AdamCoefficients<float>;
    using ParamKarnels = ComputerDetail::BasicParameterUpdateKernels<float>;

    template<class Scalar = float>
    void ValidateOptimizer(const OptimizerDense& settings);

    template<class Scalar>
    class BasicParameterUpdate final
    {
        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
        using Math = ComputerDetail::BasicArithmetiOfDT<Scalar>;
        using ParamKarnels = ComputerDetail::BasicParameterUpdateKernels<Scalar>;
        using UpdateBlock = typename ParamKarnels::Block;
        using AdamCoefficients = ComputerDetail::AdamCoefficients<double>;
        const OptimizerDense& Settings_;
        AdamCoefficients Global_{};
        AdamCoefficients Coefficients(uint64_t age) const;

    public:
        BasicParameterUpdate(const OptimizerDense& settings, uint64_t step);
        void Apply(ParamKarnels& karnels, std::span<const UpdateBlock> block) const;
        void Apply(Math& math, ParamKarnels& karnels, Tensor weight, const Tensor& gradiant, Tensor first = {},
            Tensor second = {}, std::span<const uint64_t> ages = {}) const;
    };

    template<class Scalar>
    class BasicOptimizer final
    {
        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
        using Math = ComputerDetail::BasicArithmetiOfDT<Scalar>;
        using ParamKarnels = ComputerDetail::BasicParameterUpdateKernels<Scalar>;
        using UpdateBlock = typename ParamKarnels::Block;

        struct Moments final
        {
            Tensor First;
            Tensor Second;
            std::vector<uint64_t> Ages;
        };

        OptimizerDense Settings_;
        uint64_t Step_{};
        std::vector<MomentImageDense<Scalar>> Restore_;
        std::vector<Moments> Regions_;
        std::vector<UpdateBlock> Blocks_;
        std::vector<Tensor> GradientOwners_;

    public:
        explicit BasicOptimizer(OptimizerDense settings, const TrainingCheckpointDense_t<Scalar>* restore);
        void Apply (const DensePass& pass, const BasicLayout<Scalar>& layout, std::span<const uint32_t> parameter_ids,
            std::span<const Tensor> gradiants, Memory& memory, Math& math, ParamKarnels& karnels, std::span<const Tensor> packed = {});
        void Capture(TrainingCheckpointDense_t<Scalar>& checkpoiunt, Memory& memory) const;
        bool CanMirror() const noexcept {return !Settings_.LocalAdamAge;}
        uint64_t Step() const noexcept {return Step_;}
    };
}