// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

#if defined (SN_ONEMATH_ENABLED)

#include <oneapi/math/blas.hpp>

namespace  BidirectionalInMemGraph::ComputerDetail
{
namespace {

    oneapi::math::transpose Transpose(bool enabled)
    {
        return enabled ? oneapi::math::transpose::trans : oneapi::math::transpose::nontrans;
    }
}
namespace {

    struct Extents
    {
        size_t A, B, C;
    };

    template<class Scalar>
    Extents ValidateExtent(const RowMajorGemm& g, GemmStorage<const Scalar>& a, GemmStorage<const Scalar>& b, GemmStorage<Scalar> c, bool full_pitch)
    {
        const Extents needed{
            GemmSpan((g.TransposeA ? g.K : g.M), (g.TransposeA ? g.M : g.K), g.LDA, full_pitch),
            GemmSpan((g.TransposeB ? g.N : g.K), (g.TransposeB ? g.K : g.N), g.LDB, full_pitch),
            GemmSpan(g.M, g.N, g.LDC, full_pitch)
        };
        if (needed.A > SIZE_MAX / sizeof(Scalar) || needed.B > SIZE_MAX / sizeof(Scalar) ||
            needed.C > SIZE_MAX / sizeof(Scalar) || !a.Data || !b.Data || !c.Data || needed.A > a.AccessibleElements ||
            needed.B > b.AccessibleElements || needed.C > c.AccessibleElements) 
        {
            throw std::invalid_argument("oneMath GEMM exceeds its accessible storage.");
        }
        return needed;
    }
}

    size_t GemmSpan(int64_t rows, int64_t columns, int64_t stride, bool full_pitch)
    {
        if (
            rows <= UNSIGNED_ZERO || columns <= UNSIGNED_ZERO || stride < columns ||
            rows > (std::numeric_limits<int64_t>::max() / stride)
        ) 
        {
            throw std::invalid_argument("Invalid onemath GEMM geometry");
        }

        const uint64_t MAX_ELEMENTS = std::min(uint64_t{INT64_MAX}, uint64_t{SIZE_MAX / sizeof(float)});
        const uint64_t last_row = static_cast<uint64_t>(full_pitch ? stride : columns);
        if (last_row > MAX_ELEMENTS || static_cast<uint64_t>(rows - 1) >
            ((MAX_ELEMENTS - last_row) / static_cast<uint64_t>(stride))) 
        {
            throw std::length_error("oneMath gemm span exceeds address space");
        }

        return static_cast<size_t>((static_cast<uint64_t>(rows - 1) * stride) + last_row);
    }

    // Host-pointer CPU entry point. The borrowed spans are available on return.
    template<class Scalar>
    void HostOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const Scalar> a, GemmStorage<const Scalar> b, GemmStorage<Scalar> c
    )
    {
        using CBF = sycl::buffer<Scalar>;
        if (!queue.get_device().is_cpu()) 
        {
            throw std::invalid_argument("Host oneMath GEMM requires a CPU queue");
        }

        const Extents extents = ValidateExtent(shape, a, b, c, HOST_GEMM_REQUIRES_FULL_PITCH);
        const sycl::property_list flags = sycl::property_list{sycl::property::buffer::use_host_ptr{}};
        // Read-only external arrays. The buffer API's read accessors preserve A and B.
        CBF left(const_cast<Scalar*>(a.Data), sycl::range<1>(extents.A), flags);
        CBF right(const_cast<Scalar*>(b.Data), sycl::range<1>(extents.B), flags);
        left.set_write_back(false);
        right.set_write_back(false);
        CBF result(c.Data, sycl::range<1>(extents.C), flags);
        oneapi::math::blas::row_major::gemm(queue, Transpose(shape.TransposeA), Transpose(shape.TransposeB), 
            shape.M, shape.N, shape.K, Scalar{1}, left, shape.LDA,
            right, shape.LDB, static_cast<Scalar>(shape.Beta), result, shape.LDC);
        queue.wait_and_throw();
    }

    template<class Scalar>
    sycl::event SubmitOneMathGemm(
        sycl::queue& queue,
        const RowMajorGemm& shape,
        GemmStorage<const Scalar> a, GemmStorage<const Scalar> b, GemmStorage<Scalar> c,
        const std::vector<sycl::event>& dependencies
    )
    {
        (void)ValidateExtent(shape, a, b, c, true);
        // C(row-major)^T = op(B)^T * op(A)^T. cuBLAS in the pinned
        // oneMath source rejects row-major GEMM. Use the same column-major
        // lowering as install-files/BuildTest/gemm.cpp, without moving data.
        return oneapi::math::blas::column_major::gemm(
            queue, Transpose(shape.TransposeB), Transpose(shape.TransposeA), 
            shape.N, shape.M, shape.K, 
            Scalar{1},
            b.Data, shape.LDB, 
            a.Data, shape.LDA, 
            static_cast<Scalar>(shape.Beta),
            c.Data, shape.LDC, dependencies
        );
    }

    template void HostOneMathGemm<float>(sycl::queue&, const RowMajorGemm&,
        GemmStorage<const float>, GemmStorage<const float>, GemmStorage<float>);
    template sycl::event SubmitOneMathGemm<float>(sycl::queue&, const RowMajorGemm&,
        GemmStorage<const float>, GemmStorage<const float>, GemmStorage<float>, const std::vector<sycl::event>&);
    template void HostOneMathGemm<double>(sycl::queue&, const RowMajorGemm&,
        GemmStorage<const double>, GemmStorage<const double>, GemmStorage<double>);
    template sycl::event SubmitOneMathGemm<double>(sycl::queue&, const RowMajorGemm&,
        GemmStorage<const double>, GemmStorage<const double>, GemmStorage<double>, const std::vector<sycl::event>&);
}


#endif