#include <SuperNova>

#if defined (SN_ONEMATH_ENABLED)
#include <oneapi/math/blas.hpp>

namespace  BidirectionalInMemGraph::ComputerDetail
{
namespace {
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
        if (!a.Data || !b.Data || !c.Data || needed.A > a.AccessibleElements ||
            needed.B > b.AccessibleElements || needed.C > c.AccessibleElements) 
        {
            throw std::invalid_argument("oneMath GEMM redquires full leading-dimension storage");
        }
        return needed;
    }
}
    bool SupportsOnemathGPU(const sycl::device& device)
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

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    void HostOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GSCF a, GSCF b, GemmStorage<float> c
    )
    {
        using CBF = sycl::buffer<float>;
        if (!queue.get_device().is_cpu()) 
        {
            throw std::invalid_argument("Host oneMath GEMM requires a CPU queue");
        }

        const Extents extents = ValidateExtent(shape, a, b, c);
        const sycl::property_list flags = sycl::property_list{sycl::property::buffer::use_host_ptr{}};
        // Read-only external arrays. The buffer API's read accessors preserve A and B.
        CBF left(const_cast<float*>(a.Data), sycl::range<1>(extents.A), flags);
        CBF right(const_cast<float*>(b.Data), sycl::range<1>(extents.B), flags);
        left.set_write_back(false);
        right.set_write_back(false);
        CBF result(c.Data, sycl::range<1>(extents.C), flags);
        oneapi::math::blas::row_major::gemm(queue, Transpose(shape.TransposeA), Transpose(shape.TransposeB), 
            shape.M, shape.N, shape.K, 1.0f, left, shape.LDA, 
            right, shape.LDB, shape.Beta, result, shape.LDC);
        queue.wait_and_throw();
    }

    sycl::event SubmitOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GSCF a, GSCF b, GemmStorage<float> c,
        const std::vector<sycl::event>& dependencies
    )
    {
        (void)ValidateExtent(shape, a, b, c);
        // C(row-major)^T = op(B)^T * op(A)^T. cuBLAS in the pinned
        // oneMath source rejects row-major GEMM. Use the same column-major
        // lowering as install-files/BuildTest/gemm.cpp, without moving data.
        return oneapi::math::blas::column_major::gemm(
            queue, Transpose(shape.TransposeB), Transpose(shape.TransposeA), 
            shape.N, shape.M, shape.K, 
            1.0f,
            b.Data, shape.LDB, 
            a.Data, shape.LDA, 
            shape.Beta, 
            c.Data, shape.LDC, dependencies
        );
    }

}


#endif