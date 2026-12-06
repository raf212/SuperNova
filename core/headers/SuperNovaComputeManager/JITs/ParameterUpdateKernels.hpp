// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ArithmetiOfDT.hpp"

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
        static AdamCoefficients AdapStep(
            double lr, double beta1, double beta2, 
            double epsilon, uint64_t step
        );
        
        void Adam(
            DenseTensor weight, DenseTensor first, DenseTensor second,
            const DenseTensor& gradient, const AdamCoefficients& coefficients
        );
    #endif
    };

}