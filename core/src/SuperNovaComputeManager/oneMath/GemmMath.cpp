#include <SuperNova>

#if defined (SN_ONEMATH_ENABLED)
#include <oneapi/math/blas.hpp>

namespace  
{
    oneapi::math::transpose Transpose(bool enabled)
    {
        return enabled ? oneapi::math::transpose::trans : oneapi::math::transpose::nontrans;
    }
}


#endif