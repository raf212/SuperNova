// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

namespace
{
    using namespace BidirectionalInMemGraph;
    using namespace BidirectionalInMemGraph::GMI::Dense;

    const std::array LAYERS{GMI::LayerDescription{.APCCount = 2, .APCCapacity = 2}};
    constexpr auto FLOAT32 = TensorDescription::DataType::FLOAT32_T;
    constexpr auto WEIGHT = MacroColumnOfAPC::WEIGHT_SLOT;

    DenseModelDynamics LinearRelu()
    {
        return {
            .Tensors = {
                {"weight", TensorRole::Parameter, FLOAT32, 0, {2, 3},
                 {{0, WEIGHT, 0, 0, 3}, {1, WEIGHT, 3, 0, 3}}},
                {"bias", TensorRole::Parameter, FLOAT32, 0, {2},
                 {{0, MacroColumnOfAPC::BIAS_SLOT, 0, 0, 2}}},
            },
            .TopologyFingerPrint = std::string(64, 'a'),
            .Graph = OperatorGraph{{{OperatorKind::Linear, 0, 0, 1},
                                    {OperatorKind::ReLU, 1}}, 2},
        };
    }
}

BOOST_AUTO_TEST_SUITE(DenseModelIR)

BOOST_AUTO_TEST_CASE(PreservesSplitBindingsAndGraph)
{
    const auto original = LinearRelu();
    BOOST_REQUIRE_NO_THROW(original.Validate(LAYERS));
    const auto encoded = original.Encode();
    const auto decoded = DenseModelDynamics::Decode(encoded);

    BOOST_REQUIRE_NO_THROW(decoded.Validate(LAYERS));
    BOOST_REQUIRE_EQUAL(decoded.Tensors.size(), 2u);
    BOOST_TEST(decoded.Tensors[0].Name == "weight");
    BOOST_REQUIRE_EQUAL(decoded.Tensors[0].Bindings.size(), 2u);
    BOOST_TEST(decoded.Tensors[0].Bindings[1].APCIndex == 1u);
    BOOST_TEST(decoded.Tensors[0].Bindings[1].TensorOffset == 3u);
    BOOST_TEST(decoded.TopologyFingerPrint == original.TopologyFingerPrint);
    BOOST_REQUIRE(decoded.Graph.has_value());
    BOOST_REQUIRE_EQUAL(decoded.Graph->Operators.size(), 2u);
    BOOST_TEST(decoded.Graph->Operators[0].Bias == 1u);
    BOOST_TEST(decoded.Graph->Operators[1].Input == 1u);
    BOOST_TEST(decoded.Graph->Output == 2u);
    BOOST_CHECK(decoded.Encode() == encoded);
}

BOOST_AUTO_TEST_CASE(ReadsVersionOneMetadata)
{
    // Version 1 starts with DNIR, the version number, and the tensor count.
    // An empty model has no fingerprint or graph bytes in that version.
    constexpr std::array<unsigned char, 12> LEGACY_BYTES{
        'D', 'N', 'I', 'R', 1, 0, 0, 0, 0, 0, 0, 0
    };
    const auto decoded = DenseModelDynamics::Decode(std::as_bytes(std::span{LEGACY_BYTES}));
    BOOST_TEST(decoded.Tensors.empty());
    BOOST_TEST(decoded.TopologyFingerPrint.empty());
    BOOST_TEST(!decoded.Graph.has_value());
}

BOOST_AUTO_TEST_CASE(RejectsInvalidEncoding)
{
    auto bytes = LinearRelu().Encode();
    const auto valid = bytes;

    bytes.front() = std::byte{0};
    BOOST_CHECK_THROW(DenseModelDynamics::Decode(bytes), std::invalid_argument);

    bytes = valid;
    bytes[4] = std::byte{3}; // Unsupported format version.
    BOOST_CHECK_THROW(DenseModelDynamics::Decode(bytes), std::invalid_argument);

    BOOST_CHECK_THROW(DenseModelDynamics::Decode(std::span{valid}.first(valid.size() - 1)),
                      std::invalid_argument);

    bytes = valid;
    bytes.push_back(std::byte{0});
    BOOST_CHECK_THROW(DenseModelDynamics::Decode(bytes), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(RejectsBindingHolesAndPhysicalOverlap)
{
    auto model = LinearRelu();
    auto& bindings = model.Tensors[0].Bindings;
    bindings[1].TensorOffset = 4;
    BOOST_CHECK_THROW(model.Validate(LAYERS), std::invalid_argument);

    bindings[1].TensorOffset = 3;
    bindings[1].APCIndex = 0;
    bindings[1].APCOffset = 2;
    BOOST_CHECK_THROW(model.Validate(LAYERS), std::invalid_argument);

    bindings[1].APCOffset = 3;
    BOOST_CHECK_NO_THROW(model.Validate(LAYERS)); // Adjacent ranges are valid.
}

BOOST_AUTO_TEST_CASE(RejectsFutureGraphInput)
{
    auto model = LinearRelu();
    model.Graph->Operators[0].Input = 2;
    BOOST_CHECK_THROW(model.Validate(LAYERS), std::invalid_argument);
}

BOOST_AUTO_TEST_SUITE_END()
