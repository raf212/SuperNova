// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

namespace Dense = SuperNova::GMI::Dense;

BOOST_AUTO_TEST_SUITE(dense_pass)

BOOST_AUTO_TEST_CASE(read_pass_rejects_writes)
{
    const Dense::ModelSnapshot model{};
    int stored_value = 7;
    const std::array regions{Dense::DenseResidentRegion{.Data = &stored_value}};
    const Dense::DensePass pass{.model = model, .Segments = {}, .Regions = regions,
                         .Access = Dense::PassAccess::Read};

    BOOST_CHECK_THROW(pass.WriteRegion(0), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(write_pass_exposes_only_resident_region)
{
    const Dense::ModelSnapshot model{};
    int stored_value = 7;
    const std::array regions{Dense::DenseResidentRegion{.Data = &stored_value}};
    const Dense::DensePass pass{.model = model, .Segments = {}, .Regions = regions,
                         .Access = Dense::PassAccess::Write};

    auto* region = static_cast<int*>(pass.WriteRegion(0));
    BOOST_REQUIRE_EQUAL(region, &stored_value);
    *region = 9;
    BOOST_TEST(stored_value == 9);
    BOOST_CHECK_THROW(pass.WriteRegion(regions.size()), std::invalid_argument);
}

BOOST_AUTO_TEST_SUITE_END()
