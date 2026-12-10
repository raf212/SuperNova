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

    constexpr void ValidateCoefficients(const AdamCoefficients& adam)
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

    AdamCoefficients ParameterUpdateKernels::AdamStep(double lr, double beta1, double beta2, double epsilon, uint64_t step)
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

    void ParameterUpdateKernels::Adam(DenseTensor weight, DenseTensor first, DenseTensor second, 
        const DenseTensor &gradient, const AdamCoefficients &coefficients)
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

}
#endif