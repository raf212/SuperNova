// Copyright (c) 2025 Rifatul Majumder and contributors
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

    enum class PCIVendorID : uint32_t
    {
        NVIDIA = 0x10de,
        AMD    = 0x1002,
        INTEL  = 0x8086
    };


    struct OneMathInfo
    {
        static constexpr bool HasOneMath() noexcept
        {
        #if defined (SN_ONEMATH_ENABLED)
            return true;
        #else
            return false;
        #endif
        }

        static constexpr bool HasOneMathCPU() noexcept
        {
        #if defined (SN_OB_OPENBLAS) || defined (SN_OB_NETLIB) || defined (SN_OB_MKLCPU) || defined(SN_OB_ARMPL)
            return true;
        #else
            return false;
        #endif
        }

        static constexpr bool HasOneMathGPU() noexcept
        {
        #if defined (SN_OB_CUBLAS) || defined (SN_OB_ROCBLAS) || defined (SN_OB_MKLGPU)
            return true;
        #else
            return false;
        #endif
        }

        static constexpr bool IsGPU(DenseMathBackend b) noexcept
        {
            return b == DenseMathBackend::OneMathGPU || b == DenseMathBackend::CpuAndGpu;
        }
        
    #if defined (SN_ONEMATH_ENABLED)
        static constexpr bool SupportsOneMathGPU(const sycl::device& device)
        {
            if (!device.is_gpu() || !device.has(sycl::aspect::usm_device_allocations)) 
            {
                return false;
            }

            switch (static_cast<PCIVendorID>(device.get_info<sycl::info::device::vendor_id>()))
            {
            //NVDIA
            #if defined (SN_OB_CUBLAS)
                case PCIVendorID::NVIDIA: return true;
            #endif
            //AMD
            #if defined (SN_OB_ROCBLAS)
                case PCIVendorID::AMD: return true;
            #endif
            //INTEL
            #if defined (SN_OB_MKLGPU)
                case PCIVendorID::INTEL: return true;
            #endif
                default: return false;
            }
        }

        static std::optional<sycl::device> FindGpu()
        {
            for (const sycl::device& device : sycl::device::get_devices(sycl::info::device_type::gpu)) 
            {
                if (SupportsOneMathGPU(device)) return  device;
            }
            return std::nullopt;
        }
    #endif
    };

}