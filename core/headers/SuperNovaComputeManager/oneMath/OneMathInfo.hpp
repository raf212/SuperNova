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
        static std::optional<PCIVendorID> SupportsOneMathGPU(const sycl::device& device)
        {
            if (!device.is_gpu() || !device.has(sycl::aspect::usm_device_allocations)) 
            {
                return std::nullopt;
            }

            switch (static_cast<PCIVendorID>(device.get_info<sycl::info::device::vendor_id>()))
            {
            //NVDIA
            #if defined (SN_OB_CUBLAS)
                case PCIVendorID::NVIDIA: return PCIVendorID::NVIDIA;
            #endif
            //AMD
            #if defined (SN_OB_ROCBLAS)
                case PCIVendorID::AMD: return PCIVendorID::AMD;
            #endif
            //INTEL
            #if defined (SN_OB_MKLGPU)
                case PCIVendorID::INTEL: return PCIVendorID::INTEL;
            #endif
                default: return std::nullopt;
            }
        }

        static std::optional<sycl::device> FindGpu()
        {
            for (const sycl::device& device : sycl::device::get_devices(sycl::info::device_type::gpu)) 
            {
                if (SupportsOneMathGPU(device).has_value()) return  device;
            }
            return std::nullopt;
        }
    #endif
    };

    struct InstantProfiller final
    {
        bool Cpu = true;
        std::optional<PCIVendorID> Gpu = std::nullopt;
        bool ForceCudaProfile = false;

        static constexpr InstantProfiller ActiveGpu(PCIVendorID gpu) noexcept
        {
            return {false, gpu, false};
        }
        
        [[nodiscard]] static constexpr InstantProfiller Set(bool cpu = true, std::optional<PCIVendorID> gpu = std::nullopt, 
            bool force_cuda = false) noexcept
        {
            return {cpu, gpu, force_cuda};
        }

        constexpr bool CudaProfile() const noexcept
        {
            return (Gpu.has_value() && Gpu == PCIVendorID::NVIDIA) || ForceCudaProfile;
        }
    };

}