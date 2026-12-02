#pragma once

#include "../Components/CkpRegion.hpp"

#if defined (SN_ONEMATH_ENABLED)
#include <sycl/sycl.hpp>

namespace BidirectionalInMemGraph::ComputerDetail 
{
    static bool SupportsOnemathGPU(const sycl::device& device);

    struct RowMajorGemm final
    {
        std::int64_t M{}, N{}, K{}, LDA{}, LDB{}, LDC{};
        bool TransposeA{}, TransposeB{};
        float Beta{};
    };

    template<class T>
    struct GemmStorage final
    {
        T* Data;
        size_t AccessibleElements;
    };

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    void HostoneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const float> a,
        GemmStorage<const float> b,
        GemmStorage<const float> c
    );

    // The caller owns USM allocation, context, dependencies and buffer lifetime.
    sycl::event SubmitoneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const float> a,
        GemmStorage<const float> b,
        GemmStorage<const float> c,
        const std::vector<sycl::event>& dependencies = {}
    );
}

#endif