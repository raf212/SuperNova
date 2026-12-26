// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

//State.hpp includes <SuperNova>
#include "../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{

namespace {
    constexpr bool PositiveFloat(double value)
    {
        return value > 0 && value <= std::numeric_limits<float>::max() &&
            static_cast<float>(value) > 0;
    }

    template<class T>
    constexpr void ValidateCoefficients(const AdamCoefficients<T>& adam)
    {
        if (!(adam.Beta1 >= 0 && adam.Beta1 < 1 && adam.Beta2 >= 0 && adam.Beta2 < 1) ||
            (adam.StepSize != 0 && !PositiveFloat(adam.StepSize)) ||
            !PositiveFloat(adam.SecondScale) ||
            !PositiveFloat(adam.Epsilon)
        ) 
        {
            throw std::invalid_argument("Invalid fp32 Adam coefficients");
        }
    }
}

    template<class T>
    AdamCoefficients<T> ParameterUpdateKernels::AdamStep(T lr, T beta1, T beta2, T epsilon, uint64_t step)
    {
        if (!step) throw std::invalid_argument("Adam step must be positive");
        if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1))
            throw std::invalid_argument("Invalid Adam decay");
        const AdamCoefficients co_eff{
            beta1, beta2, lr / (1 - std::pow(beta1, step)),
            std::sqrt(1 - std::pow(beta2, step)), epsilon};
        ValidateCoefficients(co_eff);
        return co_eff;
    }

    template<class T>
    void ParameterUpdateKernels::Adam(DenseTensor weight, DenseTensor first, DenseTensor second, 
        const DenseTensor &gradient, const AdamCoefficients<T> &coefficients)
    {
        ValidateCoefficients(coefficients);
        RequireSameShape(weight, gradient);
        RequireSameShape(weight, first);
        RequireSameShape(weight, second);
        const KarnelView w = Memory_.State_->WriteView(weight);
        const KarnelView m = Memory_.State_->WriteView(first);
        const KarnelView v = Memory_.State_->WriteView(second);
        const KarnelView<const float> g = Memory_.State_->View(gradient);
        const float first_gain = static_cast<float>(1 - coefficients.Beta1);
        const float second_decay = static_cast<float>(coefficients.Beta2);
        const float second_gain = static_cast<float>(1 - coefficients.Beta2);
        const float rate = static_cast<float>(coefficients.StepSize);
        const float correction = static_cast<float>(coefficients.SecondScale);
        const float eps = static_cast<float>(coefficients.Epsilon);
        RequireDisJoint(weight, first);
        RequireDisJoint(weight, second);
        RequireDisJoint(first, second);
        RequireDisJoint(weight, gradient);
        RequireDisJoint(first, gradient);
        RequireDisJoint(second, gradient);
        Memory_.State_->CountUp.Optimizer();
        Memory_.State_->ForEach(Elements(weight.Rows(), weight.Columns()), [=](size_t i){
            const float grad = g[i];
            m[i] += first_gain * (grad - m[i]);
            v[i] = (second_decay * v[i]) + (second_gain * grad * grad);
            if (rate != 0.0f) w[i] -= rate * (m[i] / (sycl::sqrt(v[i]) / correction + eps));
        });
    }

namespace {
    template<class T>
    struct AdamWork_
    {
        KarnelView<T> Weight, First, Second;
        KarnelView<const T> Gradient;
        T* Mirror;
        size_t End;
    };

    template<class T>
    struct SGDWork_
    {
        KarnelView<T> Weight;
        KarnelView<const T> Gradient;
        T* Mirror;
        size_t End;
    };

    constexpr size_t MAX_GROUP = 4;


    constexpr void ApplyRequirements(double lr, const auto *adam)
    {
        if (adam) ValidateCoefficients(*adam);
        else if (!(lr >= 0 && lr <= std::numeric_limits<float>::max()) ||
                 (lr != 0 && static_cast<float>(lr) == 0))
            throw std::invalid_argument("Invalid FP32 learning rate");
    }
}

    template<class T>
    T* ParameterUpdateKernels::MirrorView_(const ParameterUpdateKernels::Block &block, size_t elements, bool use_adam)
    {
        if (!block.Mirror.Data()) return nullptr;
        const KarnelView view = Memory_.State_->WriteView(block.Mirror);
        if (!view.Contiguous || Elements(block.Mirror.Rows(), block.Mirror.Columns()) != elements)
            throw std::invalid_argument("Optimizer mirror must cover the same contigious coordinates");
        RequireDisJoint(block.Mirror, block.Weight);
        RequireDisJoint(block.Mirror, block.Gradient);
        if (use_adam)
        {
            RequireDisJoint(block.Mirror, block.First);
            RequireDisJoint(block.Mirror, block.Second);
        }
        return view.Data;
    }

    bool ParameterUpdateKernels::Conflicts_(const Block& a, const Block& b, bool use_adam)
    {
        const std::array<const DenseTensor*, MAX_GROUP> a_writes{&a.Weight, &a.Mirror, &a.First, &a.Second};
        const std::array<const DenseTensor*, MAX_GROUP> b_writes{&b.Weight, &b.Mirror, &b.First, &b.Second};
        const size_t count = use_adam ? 4 : 2;
        for (size_t i = 0; i < count; i++) 
        {
            if ((a_writes[i]->Data() && OverLap(*a_writes[i], b.Gradient)) || 
                (b_writes[i]->Data() && OverLap(*b_writes[i], a.Gradient))) return true;
            if (a_writes[i]->Data()) 
            {
                for (size_t j = 0; j < count; j++) 
                {
                    if (b_writes[j]->Data() && OverLap(*a_writes[i], *b_writes[j])) return true;
                }
            }
        }
        return false;
    }

    template<class T>
    void ParameterUpdateKernels::ApplySGD_(std::span<const Block>& blocks, double lr)
    {
        constexpr size_t SGD_GROUP = 8;
        const size_t group_limit = Memory_.State_->GroupUpdates() ? SGD_GROUP : 1;
        for (size_t start = 0; start < blocks.size();) 
        {
            std::array<SGDWork_<T>, SGD_GROUP> items{};
            size_t count = 0, total = 0;
            while (count < group_limit && count < blocks.size() - start) 
            {
                const Block& block = blocks[start + count];
                RequireSameShape(block.Weight, block.Gradient);
                const KarnelView weight = Memory_.State_->WriteView(block.Weight);
                const KarnelView gradient = Memory_.State_->View(block.Gradient);
                RequireDisJoint(block.Weight, block.Gradient);
                const size_t elements = Elements(block.Weight.Rows(), block.Weight.Columns());
                T* mirror = MirrorView_<T>(block, elements, false);
                const std::span preceding = blocks.subspan(start, count);
                if (elements > (SIZE_MAX - total) || std::any_of(
                    preceding.begin(), preceding.end(), [&](const Block& other){
                        return Conflicts_(block, other, false);
                })) break;
                total += elements;
                items[count++] = {weight, gradient, mirror, total};
            }
            Memory_.State_->CountUp.Optimizer();
            const Block& block = blocks[start];
            if (!Memory_.State_->Gpu() && count == 1 && !items[0].Mirror &&
                block.Weight.ColumnStride() == 1 && block.Gradient.ColumnStride() == 1) 
            {
                const SGDWork_ item = items[0];
                Memory_.State_->ForEach(block.Weight.Rows(), [=](size_t row){
                    T* weight = item.Weight.Data + (row * item.Weight.RowStride);
                    const T* gradient = item.Gradient.Data + (row * item.Gradient.RowStride);
                    for (int64_t col = 0; col < item.Weight.Columns; col++) weight[col] -= lr * gradient[col];
                });
            }
            else 
            {
                Memory_.State_->ForEach(total, [=](size_t i){
                    size_t block = 0;
                    while (i >= items[block].End) block++;
                    const SGDWork_<T>& item = items[block];
                    const size_t coordinate = i - (block ? items[block -1].End : 0);
                    T& weight = item.Weight[coordinate];
                    weight -= lr * item.Gradient[coordinate];
                    if (item.Mirror) item.Mirror[coordinate] = weight;
                });
            }
            start += count;
        }
        return;
    }

    template<class T>
    void ParameterUpdateKernels::ApplyAdam_(std::span<const Block>& blocks, const AdamCoefficients<T>* adam, double sgd_lr)
    {
        const bool use_adam = adam != nullptr;
        const T first_gain = adam ? static_cast<T>(1 - adam->Beta1) : 0.0f;
        const T rate = static_cast<T>(adam ? adam->StepSize : sgd_lr);
        const T second_decay = adam ? static_cast<T>(adam->Beta2) : 0.0f;
        const T second_gain = adam ? static_cast<T>(1 - adam->Beta2) : 0.0f;
        const T correction = adam ? static_cast<T>(adam->SecondScale) : 1.0f;
        const T eps = adam ? static_cast<T>(adam->Epsilon) : 0.0f;
        const bool gpu = Memory_.State_->Gpu();

        const size_t limit = Memory_.State_->GroupUpdates() ? MAX_GROUP : 1;
        for (size_t start = 0; start < blocks.size();) 
        {
            std::array<AdamWork_<T>, MAX_GROUP> items{};
            size_t count = 0, total = 0;
            while (count < limit && count < (blocks.size() - start)) 
            {
                const Block& block = blocks[start + count];
                RequireDisJoint(block.Weight, block.Gradient);
                AdamWork_<T> item{Memory_.State_->WriteView(block.Weight), {}, {}, 
                    Memory_.State_->View(block.Gradient), nullptr, 0};
                RequireDisJoint(block.Weight, block.Gradient);
                if (adam) 
                {
                    RequireDisJoint(block.Weight, block.First);
                    RequireDisJoint(block.Weight, block.Second);
                    item.First = Memory_.State_->WriteView(block.First);
                    item.Second = Memory_.State_->WriteView(block.Second);
                    RequireDisJoint(block.Weight, block.First);
                    RequireDisJoint(block.Weight, block.Second);
                    RequireDisJoint(block.First, block.Second);
                    RequireDisJoint(block.First, block.Gradient);
                    RequireDisJoint(block.Second, block.Gradient);
                }
                const size_t elements = Elements(block.Weight.Rows(), block.Weight.Columns());
                item.Mirror = MirrorView_<T>(block, elements, use_adam);
                const std::span preceding = blocks.subspan(start, count);
                if (elements > (SIZE_MAX - total) || std::any_of(preceding.begin(), preceding.end(), [&](const Block& other){
                    return Conflicts_(block, other, use_adam);
                })) break;
                total += elements;
                item.End = total;
                items[count++] = item;
            }

            Memory_.State_->CountUp.Optimizer();
            Memory_.State_->ForEach(total, [=](size_t i){
                size_t block = 0;
                while (i >= items[block].End) block++;
                const AdamWork_<T>& item = items[block];
                const size_t coordinate = i - (block ? items[block - 1].End : 0);
                const T grad = item.Gradient[coordinate];
                const T& weight = item.Weight[coordinate];
                if (use_adam) 
                {
                    T& first = item.First[coordinate];
                    T& second = item.Second[coordinate];
                    // Match PyTorch's lerp, mul/addcmul and addcdiv boundaries.
                    // The CUDA foreach implementation contracts the square and
                    // parameter addition; the CPU implementation rounds those
                    // operations separately and scales before division.
                    first = first_gain < T{0.5} ? sycl::fma(first_gain, (grad - first), first) :
                        sycl::fma(-(T{1} - first_gain), grad - first, grad);
                    const float decayed = second_decay * second;
                    second = gpu ? sycl::fma(second_gain, grad * grad, decayed) : decayed + (second_gain * grad) * grad;
                    if (rate != 0.0f) 
                    {
                        if (gpu) 
                        {
                            // Round each intermediate to FP32 as Torch does,
                            // avoiding backend-dependent approximate division.
                            const float root = static_cast<float>(sycl::sqrt(static_cast<double>(second)));
                            const float denominator = static_cast<float>(static_cast<double>(root) / correction) + eps;
                            const float quotient = static_cast<float>(static_cast<double>(first) / denominator);
                            weight = sycl::fma(-rate, quotient, weight);
                        }
                        else 
                        {
                            const float denominator = sycl::sqrt(second) / correction + eps;
                            weight -= (rate * first) / denominator;
                        }
                    }
                }
                else weight -= rate * grad;
                if (item.Mirror) item.Mirror[coordinate] = weight;
            });
            start += count;
        }
    }


    template<class T>
    void ParameterUpdateKernels::Apply(std::span<const Block> blocks, double sgd_lr, const AdamCoefficients<T>* adam)
    {
        ApplyRequirements(sgd_lr, adam);
        const bool use_adam = adam != nullptr;
        if (!use_adam) 
        {
            ApplySGD_<T>(blocks, sgd_lr);
            return;
        }
        ApplyAdam_<T>(blocks, adam, sgd_lr);
    }

}
#endif