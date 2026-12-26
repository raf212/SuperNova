// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <SuperNova>
#include <boost/test/unit_test.hpp>

namespace SuperNovaTests 
{
    static inline void CheckNear(std::span<const float> actual, std::span<const float> expected, float tolerance = 2e-6f)
    {
        BOOST_REQUIRE_EQUAL(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            BOOST_TEST_CONTEXT("coordinate " << i)
            {
                BOOST_CHECK_SMALL(actual[i] - expected[i], tolerance);
            }
        }
    }
}

#if defined (SN_ACPP_ENABLED)
namespace SuperNovaTests 
{
    inline sycl::queue MakeQueue(const sycl::device& device)
    {
        return sycl::queue{device, [](const sycl::exception_list& errors){
            if (errors.size()) std::rethrow_exception(*errors.begin());
        }};
    }

    struct USMDeleter
    {
        sycl::queue* Queue;
        
        void operator()(float* pointer) const
        {
            Queue->wait();
            sycl::free(pointer, *Queue);
        }
    };

    using USMBuffer = std::unique_ptr<float, USMDeleter>;

    inline USMBuffer AllocateUSM(sycl::queue& queue, size_t count, sycl::usm::alloc kind)
    {
        USMBuffer buffer(sycl::malloc<float>(count, queue, kind), USMDeleter{&queue});
        BOOST_REQUIRE_MESSAGE(buffer.get() != nullptr,  "USM allocation failed");
        return buffer;
    }
}
#endif

#if defined (SN_ONEMATH_ENABLED)
namespace SuperNovaTests 
{
    using ArithmetiOfDT = BidirectionalInMemGraph::ComputerDetail::BasicArithmetiOfDT<float>;
    using BidirectionalInMemGraph::ComputerDetail::DenseMathBackend;
    using BidirectionalInMemGraph::ComputerDetail::DenseTensor;
    using BidirectionalInMemGraph::ComputerDetail::BasicParameterUpdateKernels;
    using BidirectionalInMemGraph::ComputerDetail::SyncDenseTensor;

    struct DenseMathFixture
    {
        SyncDenseTensor Memory;
        ArithmetiOfDT Math{Memory};
        BasicParameterUpdateKernels<float> Update{Memory};

        explicit DenseMathFixture(DenseMathBackend backend = DenseMathBackend::OneMathCPU) :
            Memory(backend)
        {}

        void CheckTensor(const DenseTensor& tensor, std::span<const float> expected, float tollarance = 2e-6f)
        {
            std::vector<float> actual(expected.size());
            Memory.Download(tensor, actual);
            Memory.Wait();
            CheckNear(actual, expected, tollarance);
        }
    };
}
#endif