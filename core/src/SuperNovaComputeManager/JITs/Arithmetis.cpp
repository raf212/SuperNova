// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

//State.hpp includes <SuperNova>
#include "../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{
    void ArithmetiOfDT::Uniform(DenseTensor out, float bound, RandomStream stream)
    {
        const KarnelView dest = Memory_.State_->WriteView(out);
        const size_t count = Elements(out.Rows(), out.Columns());
        if (!std::isfinite(bound) || bound <= UNSIGNED_ZERO ||  
            (count - 1) > (UINT64_MAX - stream.Offset)) 
        {
            throw std::invalid_argument("Invalid dense uniform bound or random stream range");
        }
        Memory_.State_->ForEach(count, [=](size_t i){
            dest[i] = stream.UniformSample(i, -bound, bound);
        });
    }

    
}
#endif