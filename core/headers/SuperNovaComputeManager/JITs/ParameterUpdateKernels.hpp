// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Arithmetis.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{
    template<class T>
    struct AdamCoefficients final
    {
        T Beta1, Beta2, StepSize, SecondScale, Epsilon;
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
        template<class T>
        void Apply(std::span<const Block> blocks, double lr_sgd, const AdamCoefficients<T>* adam);

        template<class T>
        static AdamCoefficients<T> AdamStep(
            T lr, T beta1, T beta2, 
            T epsilon, uint64_t step
        );

        template<class T>
        void Adam(
            DenseTensor weight, DenseTensor first, DenseTensor second,
            const DenseTensor& gradient, const AdamCoefficients<T>& coefficients
        );

    private:
        template<class T>
        T* MirrorView_(const ParameterUpdateKernels::Block& block, size_t elements, bool use_adam);

        bool Conflicts_(const Block& a, const Block& b, bool use_adam);

        template<class T>
        void ApplySGD_(std::span<const Block>& blocks, double lr);

        template<class T>
        void ApplyAdam_(std::span<const Block>& blocks, const AdamCoefficients<T>* adam, double sgd_lr);
    #endif
    };

}