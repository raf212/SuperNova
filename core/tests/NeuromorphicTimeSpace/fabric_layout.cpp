// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

using namespace BidirectionalInMemGraph;

namespace 
{
    using CFC = CoreOfFabricCoordinator;
    constexpr MacroColumnOfAPC WEIGHT = MacroColumnOfAPC::WEIGHT_SLOT;
    constexpr MacroColumnOfAPC STATE = MacroColumnOfAPC::STATE_SLOT;
    constexpr uint32_t SMALL = MINIMUM_APC_CELL_COUNT;
    constexpr uint32_t LARGE = SMALL * 2;
    constexpr std::array GROUPS{CFC::SlotLayoutGroup{2, SMALL, 1, ADS::RegionBit(WEIGHT)},
        CFC::SlotLayoutGroup{1, LARGE, 4, (uint16_t(ADS::RegionBit(WEIGHT) | uint16_t(ADS::RegionBit(STATE))))}};
    
    void SetRegion(SchemaDefinition::RegionSchemaTable& table, MacroColumnOfAPC column, uint32_t width)
    {
        SchemaDefinition::RegionSchemaRecord& region = table[static_cast<size_t>(column)];
        region.Region = column;
        region.Dtype = SchemaDefinition::DataTypeOfMacroColumn::FLOAT32_T;
        region.Protocol = SchemaDefinition::SchemaProtocols::PRIVATE_REGION;
        region.Flags = column == STATE ? SchemaDefinition::SchemaFlags::BATCHED_LAST_DIM : 
            SchemaDefinition::SchemaFlags::NONE;
        region.MatrixHeight = 1;
        region.MatrixWidth = width;
        BOOST_REQUIRE(SchemaDefinition::SealDesiredSchema(region, 0));
    }

    struct TemporaryCheckpoint
    {
        CheckpointFormat::FabricId Id = CheckpointFormat::FabricId::New();
        std::filesystem::path path = std::filesystem::temp_directory_path() / (
            "supernova-slot-layout" + std::to_string(Id.Low) + ".snf"
        );
        ~TemporaryCheckpoint()
        {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    };
}

BOOST_AUTO_TEST_SUITE(fabric_layout)

BOOST_AUTO_TEST_CASE(layout_groups_resolve_distinct_regions_batches_and_numerical_extents)
{
    APCFinilizer fabric;
    CFC::FabricInitConf init{};
    BOOST_REQUIRE(fabric.InitializeFabric(GROUPS, 1, init));
    BOOST_TEST(fabric.NumericalStorage().size() == init.MaxNumericalCells);

    SchemaDefinition::RegionSchemaTable table{};
    SchemaDefinition::MakeDisabledSchemaTable(table);
    SetRegion(table, WEIGHT, 2);
    AdaptivePackedCellContainer first, second, third;
    BOOST_REQUIRE(fabric.CreateAPC(first, table));
    BOOST_REQUIRE(fabric.CreateAPC(second, table));
    SetRegion(table, STATE, 2);
    BOOST_REQUIRE(fabric.CreateAPC(third, table));
    BOOST_TEST(third.GetThisSlotIdx() == 2u);
}

BOOST_AUTO_TEST_SUITE_END()