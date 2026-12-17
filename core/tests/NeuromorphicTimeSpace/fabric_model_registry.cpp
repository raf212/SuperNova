// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

using namespace BidirectionalInMemGraph;
using SD = SchemaDefinition;

namespace 
{
    struct ObservedFabric final : public APCFinilizer
    {
        using APCFinilizer::AssignedModel_;
        using APCFinilizer::ModelAPC_;
    };

    constexpr MacroColumnOfAPC MWS = MacroColumnOfAPC::WEIGHT_SLOT;

    SD::RegionSchemaTable SchemaFor(GMI::ModelId owner)
    {
        SD::RegionSchemaTable table{};
        SD::MakeDisabledSchemaTable(table);
        SD::RegionSchemaRecord& record = table[static_cast<size_t>(MWS)];
        record = {};
        record.Region = MWS;
        record.Dtype = SD::DataTypeOfMacroColumn::FLOAT32_T;
        record.Protocol = SD::SchemaProtocols::PRIVATE_REGION;
        record.Flags = SD::SchemaFlags::NONE;
        record.ModelInstance = owner;
        record.MatrixHeight = 1;
        record.MatrixWidth = 2;
        BOOST_REQUIRE(SD::SealDesiredSchema(record, 0));
        return table;
    }
}

BOOST_AUTO_TEST_SUITE(fabric_model_registry)

BOOST_AUTO_TEST_SUITE_END()