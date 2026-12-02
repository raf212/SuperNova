#include <SuperNova>

#if defined (SN_ONEMATH_ENABLED)
#include <oneapi/math/blas.hpp>

namespace  BidirectionalInMemGraph::ComputerDetail
{
namespace 
{
    using GSCF = GemmStorage<const float>;

    enum class PCIVendorID : uint32_t
    {
        NVIDIA = 0x10de,
        AMD    = 0x1002,
        INTEL  = 0x8086
    };

    oneapi::math::transpose Transpose(bool enabled)
    {
        return enabled ? oneapi::math::transpose::trans : oneapi::math::transpose::nontrans;
    }

    size_t Extent(int64_t rows, int64_t columns, int64_t stride)
    {
        if (
            rows <= UNSIGNED_ZERO || columns <= UNSIGNED_ZERO || stride < columns ||
            rows > (std::numeric_limits<int64_t>::max() / stride)
        ) 
        {
            throw std::invalid_argument("INvalid onemath GEMM geometry");
        }

        const uint64_t count = static_cast<uint64_t>(rows * stride);
        if (count > (std::numeric_limits<size_t>::max() / sizeof(float))) 
        {
            throw std::length_error("oneMath GEMM span exceeds address space");
        }
        return static_cast<size_t>(count);
    }

    struct Extents
    {
        size_t A, B, C;
    };

    Extents ValidateExtent(const RowMajorGemm& g, GSCF& a, GSCF& b, GemmStorage<float> c) 
    {
        const Extents needed{
            Extent((g.TransposeA ? g.K : g.M), (g.TransposeA ? g.M : g.K), g.LDA),
            Extent((g.TransposeB ? g.N : g.K), (g.TransposeB ? g.K : g.N), g.LDB),
            Extent(g.M, g.N, g.LDC)
        };
        if (!a.Data || !b.Data || needed.A > a.AccessibleElements ||
            needed.B > b.AccessibleElements || needed.C > c.AccessibleElements) 
        {
            throw std::invalid_argument("oneMath GEMM redquires full leading-dimension storage");
        }
        return needed;
    }

    bool SupportsoneMathGPU(const sycl::device& device)
    {
        if (!device.is_gpu() || !device.has(sycl::aspect::usm_device_allocations)) 
        {
            return false;
        }

        switch (device.get_info<sycl::info::device::vendor_id>())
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

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    void HostoneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GSCF a, GSCF b, GemmStorage<float> c
    )
    {
        if (!queue.get_device().is_cpu()) 
        {
            throw std::invalid_argument("Host oneMath GEMM requires a CPU queue");
        }
    }
}
}


#endif