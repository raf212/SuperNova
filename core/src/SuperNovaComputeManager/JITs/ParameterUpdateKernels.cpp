// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

//State.hpp includes <SuperNova>
#include "../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{

namespace {
    template<class Scalar>
    constexpr bool PositiveFinite(double value)
    {
        return value > 0 && value <= std::numeric_limits<Scalar>::max() &&
            static_cast<Scalar>(value) > 0;
    }

    template<class Scalar>
    constexpr void ValidateCoefficients(const AdamCoefficients<double>& adam)
    {
        if (!(adam.Beta1 >= 0 && adam.Beta1 < 1 && adam.Beta2 >= 0 && adam.Beta2 < 1) ||
            (adam.StepSize != 0 && !PositiveFinite<Scalar>(adam.StepSize)) ||
            !PositiveFinite<Scalar>(adam.SecondScale) ||
            !PositiveFinite<Scalar>(adam.Epsilon)
        ) 
        {
            throw std::invalid_argument("Invalid tensor Adam coefficients");
        }
    }
}

    template<class Scalar>
    AdamCoefficients<double> BasicParameterUpdateKernels<Scalar>::AdamStep(double lr, double beta1, double beta2, double epsilon, uint64_t step)
    {
        if (!step) throw std::invalid_argument("Adam step must be positive");
        if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1))
            throw std::invalid_argument("Invalid Adam decay");
        const AdamCoefficients<double> co_eff{
            beta1, beta2, lr / (1 - std::pow(beta1, step)),
            std::sqrt(1 - std::pow(beta2, step)), epsilon};
        ValidateCoefficients<Scalar>(co_eff);
        return co_eff;
    }

    template<class Scalar>
    AdamCoefficients<double> BasicParameterUpdateKernels<Scalar>::AdamStep(OptimizerDense &settings, uint64_t step)
    {
        return AdamStep(settings.Lr, settings.Beta1, settings.Beta2, settings.Epsilon, step);
    }


    template<class Scalar>
    void BasicParameterUpdateKernels<Scalar>::Adam(BasicDenseTensor<Scalar> weight, BasicDenseTensor<Scalar> first, BasicDenseTensor<Scalar> second,
        const BasicDenseTensor<Scalar> &gradient, const AdamCoefficients<double> &coefficients)
    {
        ValidateCoefficients<Scalar>(coefficients);
        RequireSameShape(weight, gradient);
        RequireSameShape(weight, first);
        RequireSameShape(weight, second);
        const KarnelView w = Memory_.State_->WriteView(weight);
        const KarnelView m = Memory_.State_->WriteView(first);
        const KarnelView v = Memory_.State_->WriteView(second);
        const KarnelView<const Scalar> g = Memory_.State_->View(gradient);
        const Scalar first_gain = static_cast<Scalar>(1 - coefficients.Beta1);
        const Scalar second_decay = static_cast<Scalar>(coefficients.Beta2);
        const Scalar second_gain = static_cast<Scalar>(1 - coefficients.Beta2);
        const Scalar rate = static_cast<Scalar>(coefficients.StepSize);
        const Scalar correction = static_cast<Scalar>(coefficients.SecondScale);
        const Scalar eps = static_cast<Scalar>(coefficients.Epsilon);
        RequireDisJoint(weight, first);
        RequireDisJoint(weight, second);
        RequireDisJoint(first, second);
        RequireDisJoint(weight, gradient);
        RequireDisJoint(first, gradient);
        RequireDisJoint(second, gradient);
        Memory_.State_->CountUp.Optimizer();
        Memory_.State_->ForEach(Elements(weight.Rows(), weight.Columns()), [=](size_t i){
            const Scalar grad = g[i];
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


    template<class Scalar>
    constexpr void ApplyRequirements(double lr, const auto *adam)
    {
        if (adam) ValidateCoefficients<Scalar>(*adam);
        else if (!(lr >= 0 && lr <= std::numeric_limits<Scalar>::max()) ||
                 (lr != 0 && static_cast<Scalar>(lr) == 0))
            throw std::invalid_argument("Invalid tensor learning rate");
    }
}

    template<class Scalar>
    Scalar* BasicParameterUpdateKernels<Scalar>::MirrorView_(const BasicParameterUpdateKernels<Scalar>::Block &block, size_t elements, bool use_adam)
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

    template<class Scalar>
    bool BasicParameterUpdateKernels<Scalar>::Conflicts_(const Block& a, const Block& b, bool use_adam)
    {
        const std::array<const BasicDenseTensor<Scalar>*, MAX_GROUP> a_writes{&a.Weight, &a.Mirror, &a.First, &a.Second};
        const std::array<const BasicDenseTensor<Scalar>*, MAX_GROUP> b_writes{&b.Weight, &b.Mirror, &b.First, &b.Second};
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

    template<class Scalar>
    void BasicParameterUpdateKernels<Scalar>::ApplySGD_(std::span<const Block> blocks, Scalar lr)
    {
        constexpr size_t SGD_GROUP = 8;
        const size_t group_limit = Memory_.State_->GroupUpdates() ? SGD_GROUP : 1;
        for (size_t start = 0; start < blocks.size();)
        {
            std::array<SGDWork_<Scalar>, SGD_GROUP> items{};
            size_t count = 0, total = 0;
            while (count < group_limit && count < blocks.size() - start)
            {
                const Block& block = blocks[start + count];
                RequireSameShape(block.Weight, block.Gradient);
                const KarnelView weight = Memory_.State_->WriteView(block.Weight);
                const KarnelView gradient = Memory_.State_->View(block.Gradient);
                RequireDisJoint(block.Weight, block.Gradient);
                const size_t elements = Elements(block.Weight.Rows(), block.Weight.Columns());
                Scalar* mirror = MirrorView_(block, elements, false);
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
                const SGDWork_<Scalar> item = items[0];
                Memory_.State_->ForEach(block.Weight.Rows(), [=](size_t row){
                    Scalar* weight = item.Weight.Data + (row * item.Weight.RowStride);
                    const Scalar* gradient = item.Gradient.Data + (row * item.Gradient.RowStride);
                    for (int64_t col = 0; col < item.Weight.Columns; col++) weight[col] -= lr * gradient[col];
                });
            }
            else
            {
                Memory_.State_->ForEach(total, [=](size_t i){
                    size_t block = 0;
                    while (i >= items[block].End) block++;
                    const SGDWork_<Scalar>& item = items[block];
                    const size_t coordinate = i - (block ? items[block -1].End : 0);
                    Scalar& weight = item.Weight[coordinate];
                    weight -= lr * item.Gradient[coordinate];
                    if (item.Mirror) item.Mirror[coordinate] = weight;
                });
            }
            start += count;
        }
        return;
    }

    template<class Scalar>
    void BasicParameterUpdateKernels<Scalar>::ApplyAdam_(std::span<const Block> blocks, const AdamCoefficients<double>& adam)
    {
        const Scalar first_gain = 1.0 - adam.Beta1;
        const Scalar rate = adam.StepSize;
        const Scalar second_decay = adam.Beta2;
        const Scalar second_gain = 1.0 - adam.Beta2;
        const Scalar correction = adam.SecondScale;
        const Scalar eps = adam.Epsilon;
        const bool gpu = Memory_.State_->Gpu();

        const size_t limit = Memory_.State_->GroupUpdates() ? MAX_GROUP : 1;
        for (size_t start = 0; start < blocks.size();)
        {
            std::array<AdamWork_<Scalar>, MAX_GROUP> items{};
            size_t count = 0, total = 0;
            while (count < limit && count < (blocks.size() - start))
            {
                const Block& block = blocks[start + count];
                RequireDisJoint(block.Weight, block.Gradient);
                RequireSameShape(block.Weight, block.Gradient);
                AdamWork_<Scalar> item{Memory_.State_->WriteView(block.Weight), {}, {},
                    Memory_.State_->View(block.Gradient), nullptr, 0};
                RequireSameShape(block.Weight, block.First);
                RequireSameShape(block.Weight, block.Second);
                item.First = Memory_.State_->WriteView(block.First);
                item.Second = Memory_.State_->WriteView(block.Second);
                RequireDisJoint(block.Weight, block.First);
                RequireDisJoint(block.Weight, block.Second);
                RequireDisJoint(block.First, block.Second);
                RequireDisJoint(block.First, block.Gradient);
                RequireDisJoint(block.Second, block.Gradient);
                const size_t elements = Elements(block.Weight.Rows(), block.Weight.Columns());
                item.Mirror = MirrorView_(block, elements, true);
                const std::span preceding = blocks.subspan(start, count);
                if (elements > (SIZE_MAX - total) || std::any_of(preceding.begin(), preceding.end(), [&](const Block& other){
                    return Conflicts_(block, other, true);
                })) break;
                total += elements;
                item.End = total;
                items[count++] = item;
            }

            Memory_.State_->CountUp.Optimizer();
            Memory_.State_->ForEach(total, [=](size_t i){
                size_t block = 0;
                while (i >= items[block].End) block++;
                const AdamWork_<Scalar>& item = items[block];
                const size_t coordinate = i - (block ? items[block - 1].End : 0);
                const Scalar grad = item.Gradient[coordinate];
                Scalar& weight = item.Weight[coordinate];
                Scalar& first = item.First[coordinate];
                Scalar& second = item.Second[coordinate];
                // Match PyTorch's lerp, mul/addcmul and addcdiv boundaries.
                // The CUDA foreach implementation contracts the square and
                // parameter addition; the CPU implementation rounds those
                // operations separately and scales before division.
                first = first_gain < Scalar{0.5} ? sycl::fma(first_gain, (grad - first), first) :
                    sycl::fma(-(Scalar{1} - first_gain), grad - first, grad);
                const Scalar decayed = second_decay * second;
                second = gpu ? sycl::fma(second_gain, grad * grad, decayed) : decayed + (second_gain * grad) * grad;
                if (rate != 0.0f)
                {
                    if (gpu)
                    {
                        // Avoid approximate GPU float operations, rounding back to
                        // the parameter precision at each Torch operation boundary.
                        const Scalar root = static_cast<Scalar>(sycl::sqrt(static_cast<double>(second)));
                        const Scalar denominator = static_cast<Scalar>(static_cast<double>(root) / correction) + eps;
                        const Scalar quotient = static_cast<Scalar>(static_cast<double>(first) / denominator);
                        weight = sycl::fma(-rate, quotient, weight);
                    }
                    else
                    {
                        const Scalar denominator = sycl::sqrt(second) / correction + eps;
                        weight -= (rate * first) / denominator;
                    }
                }
                if (item.Mirror) item.Mirror[coordinate] = weight;
            });
            start += count;
        }
    }


    template<class Scalar>
    void BasicParameterUpdateKernels<Scalar>::Apply(std::span<const Block> blocks, double sgd_lr, const AdamCoefficients<double>* adam)
    {
        ApplyRequirements<Scalar>(sgd_lr, adam);
        if (!adam)
        {
            ApplySGD_(blocks, static_cast<Scalar>(sgd_lr));
            return;
        }
        ApplyAdam_(blocks, *adam);
    }

}
#endif
#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail
{
    template class BasicParameterUpdateKernels<float>;
    template class BasicParameterUpdateKernels<double>;
}
#endif
