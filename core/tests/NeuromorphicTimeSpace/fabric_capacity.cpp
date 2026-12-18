// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

using namespace BidirectionalInMemGraph;

BOOST_AUTO_TEST_SUITE(fabric_capacity)

BOOST_AUTO_TEST_CASE(distinct_slot_count_and_index)
{
    // APC count boundaries.
    BOOST_TEST(!StorageAllocationDef::IsSupportedSlotCount(0));
    BOOST_TEST(StorageAllocationDef::IsSupportedSlotCount(1));
    BOOST_TEST(StorageAllocationDef::IsSupportedSlotCount(UINT32_MAX - 1u));
    BOOST_TEST(StorageAllocationDef::IsSupportedSlotCount(UINT32_MAX));
    BOOST_TEST(!StorageAllocationDef::IsSupportedSlotCount(
        uint64_t{UINT32_MAX} + 1u
    ));
    // APC index boundaries.
    BOOST_TEST(ADS::ValidateSlotIdx(0));
    BOOST_TEST(ADS::ValidateSlotIdx(UINT32_MAX - 1u));
    BOOST_TEST(!ADS::ValidateSlotIdx(UINT32_MAX));
    // Multimodel capacity arithmetic.
    BOOST_TEST(uint64_t{UINT16_MAX} * UINT16_MAX == 4'294'836'225ULL);
}

BOOST_AUTO_TEST_CASE(layout_checks_multiplication_and_allignment_before_narrowing)
{
    using Layout = StorageAllocationDef;
    uint64_t max_cells = Layout::MAX_LAYOUT_CELLS;
    const uint64_t aligned_limit = max_cells - (max_cells % 16);
    const std::optional<uint64_t> end = Layout::AlignedLayoutEnd(16, 3, 5);
    BOOST_TEST(max_cells <= (uint64_t{INT64_MAX} / sizeof(uint64_t)));
    BOOST_TEST(!Layout::AlignedLayoutEnd(max_cells + 1, 0, 0).has_value());
    BOOST_TEST(!Layout::AlignedLayoutEnd(16, UINT64_MAX, 16).has_value());
    BOOST_TEST(!Layout::AlignedLayoutEnd(max_cells - 1, 1, 2).has_value());
    BOOST_TEST(!Layout::AlignedLayoutEnd(aligned_limit, 1, 1).has_value());
    BOOST_REQUIRE(end.has_value());
    BOOST_TEST(*end == 32ULL);
}

BOOST_AUTO_TEST_CASE(relation_addresses_and_generations_keep_their_invalid_values)
{
    BOOST_TEST(EdgeBuilder::IsBoundedRelationLocatorSize(1, UINT32_MAX));
    BOOST_TEST(EdgeBuilder::PackRelationLocator(UINT32_MAX - 1u, 0, 1) == UINT32_MAX - 1u);
    BOOST_TEST(EdgeBuilder::PackRelationLocator(UINT32_MAX, 0, 1) == EdgeBuilder::RELATION_NULL);
    BOOST_TEST(EdgeBuilder::IsBoundedRelationLocatorSize(64, UINT32_MAX / 64));
    BOOST_TEST(!EdgeBuilder::IsBoundedRelationLocatorSize(64, UINT32_MAX / 64 + 1u));
    BOOST_TEST(HandleOfAPCStatic::NextGeneration(HandleOfAPCStatic::MAX_GENERATION - 1u) == 
        HandleOfAPCStatic::MAX_GENERATION);
    BOOST_TEST(!HandleOfAPCStatic::IsGenerationValid(HandleOfAPCStatic::NextGeneration(
        HandleOfAPCStatic::MAX_GENERATION)));
}

BOOST_AUTO_TEST_SUITE_END()