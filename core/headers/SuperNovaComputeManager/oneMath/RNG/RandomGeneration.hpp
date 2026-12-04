#pragma once

#include "cstdint"
#if defined (SN_ONEMATH_ENABLED)
    #include <oneapi/math/rng/device.hpp>
#endif

namespace BidirectionalInMemGraph::ComputerDetail 
{
    struct RandomStream final
    {
        uint64_t Seed;
        uint64_t Offset;
    #if defined (SN_ONEMATH_ENABLED)
        float UniformSample(uint64_t index, float lower, float upper) const
        {
            namespace RNG = oneapi::math::rng::device;
            RNG::philox4x32x10<1> engine(Seed, (Offset + index));
            RNG::uniform<float> distribution(lower, upper);
            return RNG::generate(distribution, engine);
        }
    #endif
    };
}