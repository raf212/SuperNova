// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../oneMath/oneMath.hpp"

#if defined (SN_ONEMATH_ENABLED)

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

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    void HostOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const float> a,
        GemmStorage<const float> b,
        GemmStorage<float> c
    );

    // The caller owns USM allocation, context, dependencies and buffer lifetime.
    sycl::event SubmitOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const float> a,
        GemmStorage<const float> b,
        GemmStorage<float> c,
        const std::vector<sycl::event>& dependencies = {}
    );
}

#endif