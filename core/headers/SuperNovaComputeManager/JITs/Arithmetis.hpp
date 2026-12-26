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

    template<class Scalar>
    class BasicArithmetiOfDT final
    {
        using Tensor = BasicDenseTensor<Scalar>;
        BasicSyncDenseTensor<Scalar>& Memory_;
    public:
        class PreciseRightOperand;
        explicit BasicArithmetiOfDT(BasicSyncDenseTensor<Scalar>& memory) noexcept:
            Memory_(memory)
        {}
        ~BasicArithmetiOfDT() = default;
    #if defined (SN_ONEMATH_ENABLED)
        void Uniform(Tensor out, Scalar bound, RandomStream stream);
        void Gemm(Tensor out, const Tensor& left, const Tensor& right,
            bool accumulate, bool precise_cpu = false, PreciseRightOperand* prepared_right = nullptr);
        void Add(Tensor out, const Tensor& input);
        void Tanh(Tensor out);
        void TanhBackward(Tensor gradient, const Tensor& activation);
        void AddBias(Tensor out, const Tensor& bias, DenseActivation activation = DenseActivation::Identity);
        void AddBiasPair(Tensor out, const Tensor& first, const Tensor& second);
        void RecurrentDerivative(Tensor upstream, const Tensor hidden,
            const Tensor& recurrence, bool tanh);
        bool RecurrentTemporal(Tensor sequence, const Tensor& hidden, const Tensor& weight,
            size_t batch, bool tanh, bool backward, bool title_weight = false, bool* tiled = nullptr,
            Tensor trace_sum = {}, Tensor trace_combined = {});
        Tensor Relu(const Tensor input);
        void ReluInPlace(Tensor activation);
        void ReluBackward(Tensor gradient, const Tensor& activation);
        Tensor ReluBakward(const Tensor& gradient, const Tensor& activation);
        Tensor SumRows(const Tensor& input);
        Tensor MSE(const Tensor& input, const Tensor& target);
        Tensor MSEBackward(const Tensor& input, const Tensor& target);
        Tensor MSEBackward(
            const Tensor& seed,
            const Tensor& input,
            const Tensor& target
        );
        Tensor SGD(Tensor weigt, const Tensor& gradient, double lr);
        Tensor CrossEntropy(const Tensor& logits, const Tensor& labels);
        std::pair<Tensor, Tensor> CrossEntropyWithGradient(const Tensor& logits, const Tensor& labels);
        Tensor CrossEntropyBackward(const Tensor& logits, const Tensor& labels);
        Tensor CrossEntropyBackward(
            const Tensor& seed,
            const Tensor& logits,
            const Tensor& label
        );
    private:
        Tensor CrossEntropyDerivative_(
            const Tensor* seed,
            const Tensor& logits,
            const Tensor& lables
        );
        Tensor MSEDerivative_(
            const Tensor* seed,
            const Tensor& input,
            const Tensor& target
        );

        void PreciseCpuGemm_(Tensor out, const Tensor& left, const Tensor& right,
            bool accumulate, PreciseRightOperand* prepared_right);
    #endif
    };

    // A prepared operand is valid only while its tensor is immutable.
    // Recurrent forward owns one per layer, within a single admitted pass.
    template<class Scalar>
    class BasicArithmetiOfDT<Scalar>::PreciseRightOperand
    {
        friend class BasicArithmetiOfDT;
        Tensor Source_;
        std::vector<double> Values_;
    public:
        PreciseRightOperand() = default;
    };
    template<TrainingInput Input>
    using TrainingMath = BasicArithmetiOfDT<TrainingScalar<Input>>;

    using ArithmetiOfDT = BasicArithmetiOfDT<float>;
}