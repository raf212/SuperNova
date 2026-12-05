// Copyright (c) 2025 Rifatul Majumder
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../Components/CkpRegion.hpp"

namespace BidirectionalInMemGraph::ComputerDetail
 
{
    enum class DenseMathBackend : uint8_t
    {
        OneMathCPU = 0,
        OneMathGPU = 1,
        CpuAndGpu = 2
    };

    struct OneMathInfo
    {
        static bool HasOneMath() noexcept;
        static bool HasOneMathCPU() noexcept;
        static bool HasOneMathGPU() noexcept;
        static constexpr bool IsGPU(DenseMathBackend b) noexcept
        {
            return b == DenseMathBackend::OneMathGPU || b == DenseMathBackend::CpuAndGpu;
        }
        
    #if defined (SN_ONEMATH_ENABLED)
        static bool SupportsGPU(const sycl::device& device);
        static std::optional<sycl::device> FindGpu();
    #endif
    };

}