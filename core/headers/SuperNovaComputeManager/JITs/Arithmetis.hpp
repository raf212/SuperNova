// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../oneMath/oneMath.hpp"

#if defined (SN_ONEMATH_ENABLED)
    #include "Gemms.hpp"
#endif

namespace BidirectionalInMemGraph::ComputerDetail
{
    enum class DenseActivation : uint8_t
    {
        Identity = 0,
        Relu = 1,
        Tanh = 3
    };

    class ArithmetiOfDT final
    {
        SyncDenseTensor& Memory_;
    public:
        class PreciseRightOperand;
        explicit ArithmetiOfDT(SyncDenseTensor& memory) noexcept:
            Memory_(memory)
        {}
        ~ArithmetiOfDT() = default;
    #if defined (SN_ONEMATH_ENABLED)
        void Uniform(DenseTensor out, float bound, RandomStream stream);
        void Gemm(DenseTensor out, const DenseTensor& left, const DenseTensor& right, 
            bool accumulate, bool precise_cpu = false, PreciseRightOperand* prepared_right = nullptr);
        void Add(DenseTensor out, const DenseTensor& input);
        void Tanh(DenseTensor out);
        void TanhBackward(DenseTensor gradient, const DenseTensor& activation);
        void AddBias(DenseTensor out, const DenseTensor& bias, DenseActivation activation = DenseActivation::Identity);
        void AddBiasPair(DenseTensor out, const DenseTensor& first, const DenseTensor& second);
        void RecurrentDerivative(DenseTensor upstream, const DenseTensor hidden, 
            const DenseTensor& recurrence, bool tanh);
        bool RecurrentTemporal(DenseTensor sequence, const DenseTensor& hidden, const DenseTensor& weight,
            size_t batch, bool tanh, bool backward, bool title_weight = false, bool* title = nullptr,
            DenseTensor trace_sum = {}, DenseTensor trace_combined = {});
        DenseTensor Relu(const DenseTensor input);
        void ReluInPlace(DenseTensor activation);
        void ReluBackward(DenseTensor gradient, const DenseTensor& activation);
        DenseTensor ReluBakward(const DenseTensor& gradient, const DenseTensor& activation);
        DenseTensor SumRows(const DenseTensor& input);
        DenseTensor MSE(const DenseTensor& input, const DenseTensor& target);
        DenseTensor MSEBackward(const DenseTensor& input, const DenseTensor& target);
        DenseTensor MSEBackward(
            const DenseTensor& seed, 
            const DenseTensor& input,
            const DenseTensor& target
        );
        DenseTensor SGD(DenseTensor weigt, const DenseTensor& gradient, double lr);
        DenseTensor CrossEntropy(const DenseTensor& logits, const DenseTensor& labels);
        std::pair<DenseTensor, DenseTensor> CrossEntropyWithGradient(const DenseTensor& logits, const DenseTensor& labels);
        DenseTensor CrossEntropyBackward(const DenseTensor& logits, const DenseTensor& labels);
        DenseTensor CrossEntropyBackward(
            const DenseTensor& seed, 
            const DenseTensor& logits,
            const DenseTensor& label
        );
    private:
        DenseTensor CrossEntropyDerivative_(
            const DenseTensor* seed, 
            const DenseTensor& logits,
            const DenseTensor& label
        );
        DenseTensor MSEDerivative_(
            const DenseTensor* seed, 
            const DenseTensor& input,
            const DenseTensor& target
        );

        void CpuGemm_(DenseTensor out, const DenseTensor& left, const DenseTensor& right, 
            bool accumulate, PreciseRightOperand* prepared_right = nullptr);
    #endif
    };

    // A prepared operand is valid only while its tensor is immutable.
    // Recurrent forward owns one per layer, within a single admitted pass.
    class ArithmetiOfDT::PreciseRightOperand
    {
        friend class ArithmetiOfDT;
        DenseTensor Source_;
        std::vector<double> Values_;
    public:
        PreciseRightOperand() = default;
    };
}