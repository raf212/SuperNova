// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../Support/Support.hpp"

namespace 
{
    using namespace BidirectionalInMemGraph::ComputerDetail;
    using namespace SuperNovaTests;

    template<class Transform>
    void ReductionCpuGpu(uint64_t count, Transform transform, float expected)
    {
        float sum = -123.0f;
        BOOST_REQUIRE(Reduction::CPU(count, transform, sum));
        BOOST_CHECK_EQUAL(sum, expected);
    #if defined (SN_ACPP_ENABLED)
        if (sycl::device::get_devices(sycl::info::device_type::gpu).empty()) 
        {
            BOOST_TEST_MESSAGE("No GPU availavle; CPU reduction tested.");
            return;
        }
        Device device;
        BOOST_REQUIRE(device.ConfigureGPU());
        if (!device.StagingAvailable()) 
        {
            BOOST_TEST_MESSAGE("GPU device Usm unavailavle; CPU reduction tested.");
            return;
        }
        sum = - 123.0f;
        BOOST_REQUIRE(Reduction::GPU(device, count, transform, sum));
        BOOST_CHECK_EQUAL(sum, expected);
    #endif
    }

#if defined (SN_ACPP_ENABLED)
    void CheckSyclSubmission(const sycl::device& device)
    {
        sycl::queue queue = MakeQueue(device);
        constexpr size_t COUNT = 4;

        const USMBuffer buffer = AllocateUSM(queue, COUNT, sycl::usm::alloc::shared);
        const USMBuffer sum = AllocateUSM(queue, 1, sycl::usm::alloc::shared);

        float* data = buffer.get();
        const std::array<sycl::event, 1> initialized{
            queue.fill(data, 2.0f, COUNT)
        };
        const auto Scale___ = [data](uint64_t i) noexcept 
        {
            data[i] *= static_cast<float>(i);
        };
        const auto Read___ = [data](uint64_t i) noexcept
        {
            return data[i];
        };
        
        BOOST_CHECK_THROW(
            Executor::Submit(queue, COUNT, COUNT - 1, Scale___),
            std::invalid_argument
        );
        //null reduction
        BOOST_CHECK_THROW(
            Reduction::Submit(queue, COUNT, Read___, static_cast<float*>(nullptr)), 
            std::invalid_argument
        );
        //empty reduction
        BOOST_CHECK_THROW(
            Reduction::Submit(queue, 0, Read___, sum.get()),
            std::invalid_argument
        );

        Executor::Submit(queue, 1, COUNT, Scale___, initialized).wait_and_throw();

        CheckNear({data, COUNT}, std::array{2.0f, 2.0f, 4.0f, 6.0f});

        *sum = -123.0f;
        Reduction::Submit(queue, COUNT, Read___, sum.get()).wait_and_throw();

        BOOST_CHECK_EQUAL(*sum, 14.0f);
    }
#endif
}

BOOST_AUTO_TEST_SUITE(reduction_execution)

BOOST_AUTO_TEST_CASE(host_execution_and_reduction)
{
    static constexpr float EXPECTED = 0 + 1 + (2 * 2) + (3 * 3) + 0;

    std::array<float, 5> values{};
    BOOST_REQUIRE(Executor::CPU(1, 4, [&values](uint64_t i) noexcept{
        values[i] = static_cast<float>(i * i);
    }));
    CheckNear(values, std::array{0.0f, 1.0f, 4.0f, 9.0f, 0.0f});
    ReductionCpuGpu(values.size(), [values](uint64_t i) noexcept{
        return values[i];
    }, EXPECTED);
}

#if defined (SN_ACPP_ENABLED)
BOOST_AUTO_TEST_CASE(sycl_submission_honors_dependencies_and_validates_ranges)
{
    using SUDT = sycl::info::device_type;
    
    for (const SUDT type :{SUDT::cpu, SUDT::gpu}) 
    {
        const std::vector<sycl::device> devices = sycl::device::get_devices(type);
        const auto device = std::ranges::find_if(devices, [](const sycl::device& candidate){
            return candidate.has(sycl::aspect::usm_shared_allocations);
        });
        if (device == devices.end()) 
        {
            BOOST_TEST_MESSAGE("Compitible SYCL device unavailavle");
            continue;
        }
        BOOST_TEST_CONTEXT(device->get_info<sycl::info::device::name>())
        {
            CheckSyclSubmission(*device);
        }
    }
}
#endif


BOOST_AUTO_TEST_SUITE_END()

