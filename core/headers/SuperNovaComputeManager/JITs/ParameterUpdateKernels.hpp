// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Arithmetis.hpp"

namespace BidirectionalInMemGraph::GMI::Dense {struct OptimizerDense;}

namespace BidirectionalInMemGraph::ComputerDetail 
{
    template<class T>
    struct AdamCoefficients final
    {
        T Beta1, Beta2, StepSize, SecondScale, Epsilon;
    };

    template<class Scalar>
    class BasicParameterUpdateKernels final
    {
        using OptimizerDense = GMI::Dense::OptimizerDense;
        using Tensor = BasicDenseTensor<Scalar>;
        BasicSyncDenseTensor<Scalar>& Memory_;

    public:
        explicit BasicParameterUpdateKernels(BasicSyncDenseTensor<Scalar>& memory) noexcept:
            Memory_(memory)
        {}
        ~BasicParameterUpdateKernels() = default;

    #if defined (SN_ONEMATH_ENABLED)
        struct Block
        {
            Tensor Weight, Gradient, First, Second;
            Tensor Mirror{};
        };

        // Blocks are submitted in order. Only pairwise independent blocks may share a launch.
        void Apply(std::span<const Block> blocks, double lr_sgd, const AdamCoefficients<double>* adam);

        static AdamCoefficients<double> AdamStep(double lr, double beta1, double beta2,
            double epsilon, uint64_t step
        );
        static AdamCoefficients<double> AdamStep(OptimizerDense& optimizer, uint64_t step);

        void Adam(
            Tensor weight, Tensor first, Tensor second,
            const Tensor& gradient, const AdamCoefficients<double>& coefficients
        );

    private:
        Scalar* MirrorView_(const Block& block, size_t elements, bool use_adam);

        bool Conflicts_(const Block& a, const Block& b, bool use_adam);

        void ApplySGD_(std::span<const Block> blocks, Scalar lr);

        void ApplyAdam_(std::span<const Block> blocks, const AdamCoefficients<double>& adam);
    #endif
    };

    template<TrainingInput Input>
    using TrainingUpdates = BasicParameterUpdateKernels<TrainingScalar<Input>>;

}