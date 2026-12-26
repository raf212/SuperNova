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
            (void)BasicParameterUpdateKernels<Scalar>::AdamStep(
                settings.Lr, settings.Beta1, settings.Beta2, settings.Epsilon, 1);
        }
    }

    // template<class Scalar>
    // AdamCoefficients<double> BasicParameterUpdate<Scalar>::Coefficients(uint64_t age) const 
    // {

    // }

}