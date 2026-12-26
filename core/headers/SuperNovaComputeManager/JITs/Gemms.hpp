// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../oneMath/oneMath.hpp"

#if defined (SN_ONEMATH_ENABLED)
#include <oneapi/math/rng/device.hpp>

namespace BidirectionalInMemGraph::ComputerDetail 
{
    struct RowMajorGemm final
    {
        int64_t M{}, N{}, K{}, LDA{}, LDB{}, LDC{};
        bool TransposeA{}, TransposeB{};
        float Beta{};
    };

    template<class T>
    struct GemmStorage final
    {
        T* Data;
        size_t AccessibleElements;
    };

    inline constexpr bool HOST_GEMM_REQUIRES_FULL_PITCH = 
    #if defined (SN_OB_NETLIB) && !defined (SN_OB_OPENBLAS) && !defined (SN_OB_MKLCPU) && !defined (SN_OB_ARMPL)
        false;
    #else
        true;
    #endif

    size_t GemmSpan(int64_t row, int64_t columns, int64_t stride, bool full_pitch);

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    template<class Scalar = float>
    void HostOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const Scalar> a,
        GemmStorage<const Scalar> b,
        GemmStorage<Scalar> c
    );

    // The caller owns USM allocation, context, dependencies and buffer lifetime.
    template<class Scalar = float>
    sycl::event SubmitOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const Scalar> a,
        GemmStorage<const Scalar> b,
        GemmStorage<Scalar> c,
        const std::vector<sycl::event>& dependencies = {}
    );
}

#endif