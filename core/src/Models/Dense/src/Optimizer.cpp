// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../Optimizer.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    using namespace ComputerDetail;

    template<class Scalar>
    void ValidateOptimizer(const OptimizerDense& settings)
    {
        Require(settings.Lr >= 0 && settings.Lr <= std::numeric_limits<Scalar>::max() &&
                (settings.Lr == 0 || static_cast<Scalar>(settings.Lr) > 0) &&
                settings.Beta1 >= 0 && settings.Beta1 < 1 && settings.Beta2 >= 0 && settings.Beta2 < 1 &&
                std::isfinite(settings.Epsilon) && settings.Epsilon > 0 &&
                (settings.Kind == OptimizerKindDense::Adam ||
                 (settings.Kind == OptimizerKindDense::SGD && !settings.LocalAdamAge)),
                "Invalid Dense optimizer settings.");
        if (settings.Kind == OptimizerKindDense::Adam)
        {
            (void)BasicParameterUpdateKernels<Scalar>::AdamStep(settings, 1);
        }
    }

    template<class Scalar>
    BasicParameterUpdate<Scalar>::BasicParameterUpdate(const OptimizerDense& settings, uint64_t step) :
        Settings_(settings)
    {
        if (settings.Kind == OptimizerKindDense::Adam && !settings.LocalAdamAge) Global_ = Coefficients(step);
    }

    template<class Scalar>
    AdamCoefficients<double> BasicParameterUpdate<Scalar>::Coefficients(uint64_t age) const 
    {
        return BasicParameterUpdateKernels<Scalar>::AdamStep(Settings_, age);
    }

    template<class Scalar>
    void BasicParameterUpdate<Scalar>::Apply(Math &math, ParamKarnels &karnels, Tensor weight, const Tensor &gradient, 
        Tensor first, Tensor second, std::span<const uint64_t> ages) const
    {
        if (Settings_.Kind == OptimizerKindDense::SGD)
        {
            math.SGD(weight, gradient, Settings_.Lr);
            return;
        }
        if (!Settings_.LocalAdamAge) 
        {
            karnels.Adam(weight, first, second, gradient, Global_);
        }
        weight = weight.Flat();
        first = first.Flat();
        second = second.Flat();
        const BasicDenseTensor<Scalar> flat_gradient = gradient.Flat();
        Requires(ages.size() == static_cast<size_t>(weight.Columns()), "Invalid optimizer age geometry");
        for (size_t start = 0; start < ages.size();) 
        {
            size_t end = start + 1;
            while (end < ages.size() && ages[end] == ages[start]) end++;
            const size_t count = end - start;
            karnels.Adam(weight.Slice(false, start, count), first.Slice(false, start, count),
                second.Slice(false, start, count), flat_gradient.Slice(false, start, count), 
                Coefficients(ages[start] + 1));
            start = end;
        }
    }

    template<class Scalar>
    void BasicParameterUpdate<Scalar>::Apply(ParamKarnels &karnels, std::span<const UpdateBlock> block) const
    {
        karnels.Apply(block, Settings_.Lr, 
            Settings_.Kind == OptimizerKindDense::Adam ? &Global_ : nullptr);
    }
}