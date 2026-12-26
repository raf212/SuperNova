// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

using namespace BidirectionalInMemGraph;

namespace
{
    using GM = GHGFLayerModel;
    using Role = GM::GHGFNodeRole;
    using Operation = EdgeBuilder::StructureOperation;
    using Status = GM::GHGFConcurrentOperation;
    constexpr auto H = FabricSegments::VALUE_PARENT_EDGE_TABLE_H;
    constexpr auto V = FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V;

    struct GraphFixture : GHGFModelConstructor
    {
        std::array<GHGFNode, 4> Nodes;

        GraphFixture()
        {
            GM::GHGFStorageProfile profile{};
            BOOST_REQUIRE(GM::MakeDefaultGHGFStorageProfile(profile, 1, 2));
            const std::array roles{Role::VALUE, Role::VALUE, Role::VALUE, Role::OBSERVATION};
            const std::array connections{GM::GHGFConnection{0, 3, H, 0.5f}};
            GHGFModelConstructionValues values{Nodes, roles, connections, true};
            BOOST_REQUIRE(ConstructGHGFModel(values, profile));
        }

        GM::GHGFParentExecutionSnapshot Snapshot()
        {
            GM::GHGFParentExecutionSnapshot snapshot{};
            BOOST_REQUIRE(ReadGHGFParentExecutionSnapshot_(3, H, snapshot, DEFAULT_MAX_TRIES) ==
                          FabricToAPCLinker::SeqLockedOperation::FOUND);
            return snapshot;
        }
    };
}

BOOST_AUTO_TEST_SUITE(graph_mutation)

BOOST_FIXTURE_TEST_CASE(binary_training_input_precision, GraphFixture)
{
    GHGFLearningConfig learning{};
    // This fixture enables structural learning, which owns both coupling updates.
    learning.HCouplingLearningRate = 0;
    learning.VCouplingLearningRate = 0;
    const std::array<uint8_t, 1> binary{1};
    const std::array<float, 2> oversized{0, 1};
    const std::array<double, 1> invalid{1.0 + 1e-10};
    BOOST_CHECK(!TrainModelNONVectorized(2, std::span<const float>{oversized}, learning));
    BOOST_CHECK(!TrainModelNONVectorized(1, std::span<const double>{invalid}, learning));
    BOOST_CHECK(TrainModelNONVectorized(1, std::span<const uint8_t>{binary}, learning));
}

BOOST_FIXTURE_TEST_CASE(add_replace_remove_preserves_couplings_and_rejects_stale_edits, GraphFixture)
{
    const auto initial = Snapshot();
    BOOST_REQUIRE_EQUAL(std::popcount(initial.ParentMask), 1);
    GM::GHGFStructureMutation edit{Operation::ADD_PARENT, 3, UINT32_MAX, 1, H, 0.75f, initial.RowSequence};
    const auto added = TryApplyGHGFStructureMutation(edit);
    BOOST_REQUIRE(added.Result == Status::SUCCESS);
    const auto after_add = Snapshot();
    BOOST_CHECK_EQUAL(std::popcount(after_add.ParentMask), 2);
    BOOST_CHECK_EQUAL(after_add.ParentHandles[added.PublishedOrdinal].Slot, 1u);
    BOOST_CHECK_EQUAL(after_add.Couplings[added.PublishedOrdinal], 0.75f);
    BOOST_CHECK(TryApplyGHGFStructureMutation(edit).Result == Status::STALE);

    edit = {Operation::REPLACE_PARENT, 3, 1, 2, H, 0.25f, after_add.RowSequence};
    const auto replaced = TryApplyGHGFStructureMutation(edit);
    BOOST_REQUIRE(replaced.Result == Status::SUCCESS);
    const auto after_replace = Snapshot();
    BOOST_CHECK_EQUAL(std::popcount(after_replace.ParentMask), 2);
    BOOST_CHECK_EQUAL(after_replace.ParentHandles[replaced.PublishedOrdinal].Slot, 2u);
    BOOST_CHECK_EQUAL(after_replace.Couplings[replaced.PublishedOrdinal], 0.25f);

    edit = {Operation::REMOVE_PARENT, 3, 2, UINT32_MAX, H, 0.0f, after_replace.RowSequence};
    BOOST_REQUIRE(TryApplyGHGFStructureMutation(edit).Result == Status::SUCCESS);
    const auto after_remove = Snapshot();
    BOOST_CHECK_EQUAL(std::popcount(after_remove.ParentMask), 1);
    const auto ordinal = std::countr_zero(after_remove.ParentMask);
    BOOST_CHECK_EQUAL(after_remove.ParentHandles[ordinal].Slot, 0u);
    edit = {Operation::REMOVE_PARENT, 3, 0, UINT32_MAX, H, 0.0f, after_remove.RowSequence};
    BOOST_CHECK(TryApplyGHGFStructureMutation(edit).Result == Status::REJECTED);
    BOOST_CHECK_EQUAL(Snapshot().RowSequence, after_remove.RowSequence);
}

BOOST_FIXTURE_TEST_CASE(invalid_edges_and_cycles_do_not_change_graph, GraphFixture)
{
    const auto initial = Snapshot();
    GM::GHGFStructureMutation edit{Operation::ADD_PARENT, 3, UINT32_MAX, 3, H, 1.0f, initial.RowSequence};
    BOOST_CHECK(TryApplyGHGFStructureMutation(edit).Result == Status::REJECTED);
    edit.NewParent = 1;
    edit.Edge = V;
    GM::GHGFStructureSnapshot vertical{};
    BOOST_REQUIRE(ReadStructureSnapshotConcurrently(3, V, vertical) == Status::SUCCESS);
    edit.ExpectedRowSequence = vertical.RowSequence;
    BOOST_CHECK(TryApplyGHGFStructureMutation(edit).Result == Status::REJECTED);
    edit.Edge = H;
    edit.ExpectedRowSequence = initial.RowSequence;
    edit.Coupling = std::numeric_limits<float>::quiet_NaN();
    BOOST_CHECK(TryApplyGHGFStructureMutation(edit).Result == Status::REJECTED);
    BOOST_CHECK_EQUAL(Snapshot().RowSequence, initial.RowSequence);
    BOOST_CHECK_EQUAL(Snapshot().ParentMask, initial.ParentMask);
}

BOOST_FIXTURE_TEST_CASE(raw_apc_mutations_cannot_bypass_model_publication, GraphFixture)
{
    using Result = AdaptivePackedCellContainer::MutationResult;
    const auto initial = Snapshot();
    const auto identity = [&](uint32_t slot) {
        Role role{};
        uint32_t generation{};
        BOOST_REQUIRE(ReadGHGFNodeIdentity_(slot, role, generation));
        return EdgeBuilder::ParentIDGeneration{generation, slot};
    };
    const auto child = identity(3);
    BOOST_CHECK(Fabric_->AddParentByIdentity(identity(1), child, H, 8, 8) == Result::INVALID);
    BOOST_CHECK(Fabric_->ReplaceParentByIdentity(identity(0), identity(2), child, H, 8, 8) == Result::INVALID);
    BOOST_CHECK(Fabric_->RemoveParentByIdentity(identity(0), child, H, 8, 8) == Result::INVALID);
    BOOST_CHECK_EQUAL(Snapshot().ParentMask, initial.ParentMask);
    BOOST_CHECK_EQUAL(Snapshot().RowSequence, initial.RowSequence);
}

BOOST_AUTO_TEST_SUITE_END()
