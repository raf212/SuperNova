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

BOOST_AUTO_TEST_SUITE_END()

