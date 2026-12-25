// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Arithmetis.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{
    struct AdamCoefficients final
    {
        double Beta1, Beta2, StepSize, SecondScale, Epsilon;
    };

    class ParameterUpdateKernels final
    {
        SyncDenseTensor& Memory_;

    public:
        explicit ParameterUpdateKernels(SyncDenseTensor& memory) noexcept: 
            Memory_(memory)
        {}
        ~ParameterUpdateKernels() = default;

    #if defined (SN_ONEMATH_ENABLED)
        struct Block
        {
            DenseTensor Weight, Gradient, First, Second;
            DenseTensor Mirror{};
        };

        // Blocks are submitted in order. Only pairwise independent blocks may share a launch.
        void Apply(std::span<const Block> blocks, double lr_sgd, const AdamCoefficients* adam);
        static AdamCoefficients AdamStep(
            double lr, double beta1, double beta2, 
            double epsilon, uint64_t step
        );
        void Adam(
            DenseTensor weight, DenseTensor first, DenseTensor second,
            const DenseTensor& gradient, const AdamCoefficients& coefficients
        );

    private:
        float* MirrorView_(const ParameterUpdateKernels::Block& block, size_t elements, bool use_adam);

        bool Conflicts_(const Block& a, const Block& b, bool use_adam);

        void ApplySGD_(std::span<const Block>& blocks, double lr);

        void ApplyAdam_(std::span<const Block>& blocks, const AdamCoefficients* adam);
    #endif
    };

}