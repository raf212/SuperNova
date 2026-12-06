// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../oneMath/oneMath.hpp"

#if defined (SN_ONEMATH_ENABLED)
    #include "Gemms.hpp"
#endif

namespace BidirectionalInMemGraph::ComputerDetail
{
    class ArithmetiOfDT final
    {
        SyncDenseTensor& Memory_;
    public:
        explicit ArithmetiOfDT(SyncDenseTensor& memory) noexcept:
            Memory_(memory)
        {}
        ~ArithmetiOfDT() = default;
    #if defined (SN_ONEMATH_ENABLED)
        void Uniform(DenseTensor out, float bound, RandomStream stream);
        void Gemm(DenseTensor out, const DenseTensor& left, const DenseTensor& right, bool accumulate);
        void Add(DenseTensor out, const DenseTensor& input);
        void Tanh(DenseTensor out);
        void TanhBackward(DenseTensor gradient, const DenseTensor& activation);
        void AddBias(DenseTensor out, const DenseTensor& bias);
        DenseTensor Relu(const DenseTensor input);
        DenseTensor ReluBakward(const DenseTensor& gradient, const DenseTensor& activation);
        DenseTensor SumRows(const DenseTensor& input);
        DenseTensor MSE(const DenseTensor& input, const DenseTensor& terget);
        DenseTensor MSEBackward(
            const DenseTensor& seed, 
            const DenseTensor& input,
            const DenseTensor& target
        );
        DenseTensor SGD(DenseTensor weigt, const DenseTensor& gradient, double lr);
    #endif
    };
}