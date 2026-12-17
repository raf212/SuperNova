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
    constexpr uint64_t NUMERICAL_CELLS = uint64_t{2} * SMALL + LARGE;
    constexpr std::array GROUPS{CFC::SlotLayoutGroup{2, SMALL, 1, ADS::RegionBit(WEIGHT)},
        CFC::SlotLayoutGroup{1, LARGE, 4, static_cast<uint16_t>(ADS::RegionBit(WEIGHT) | ADS::RegionBit(STATE))}};
    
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
        std::filesystem::path Path = std::filesystem::temp_directory_path() / (
            "supernova-slot-layout" + std::to_string(Id.Low) + ".snf"
        );
        ~TemporaryCheckpoint()
        {
            std::error_code error;
            std::filesystem::remove(Path, error);
        }
    };
}

BOOST_AUTO_TEST_SUITE(fabric_layout)

BOOST_AUTO_TEST_CASE(layout_groups_resolve_distinct_regions_batches_and_numerical_extents)
{
    APCFinilizer fabric;
    CFC::FabricInitConf init{};
    init.MaxNumericalCells = NUMERICAL_CELLS;
    BOOST_REQUIRE(fabric.InitializeFabric(GROUPS, 1, init));
    BOOST_TEST(fabric.NumericalStorage().size() == NUMERICAL_CELLS);

    SchemaDefinition::RegionSchemaTable table{};
    SchemaDefinition::MakeDisabledSchemaTable(table);
    SetRegion(table, WEIGHT, 2);
    AdaptivePackedCellContainer first, second, third;
    BOOST_REQUIRE(fabric.CreateAPC(first, table));
    BOOST_REQUIRE(fabric.CreateAPC(second, table));
    SetRegion(table, STATE, GROUPS[1].BatchCapacity);
    BOOST_REQUIRE(fabric.CreateAPC(third, table));
    BOOST_TEST(third.GetThisSlotIdx() == 2u);
    BOOST_TEST(fabric.MatrixViewRow(0).size() == 1u);
    BOOST_TEST(fabric.PrefetchNumerical(2, LARGE -1, 1));
    BOOST_TEST(!fabric.PrefetchNumerical(1, SMALL, 1));
    BOOST_TEST(fabric.PrefetchNumerical(1, SMALL - 1, 1));

    constexpr uint32_t first_generation = HandleOfAPCStatic::FIRST_GENERATION;
    {
        SNTOComputerBridge<float> small_res = fabric.PinNumericRegion<float>(1, WEIGHT, 0, first_generation);
        SNTOComputerBridge<float> missing = fabric.PinNumericRegion<float>(1, STATE, 0, first_generation);
        SNTOComputerBridge<float> large = fabric.PinNumericRegion<float>(2, WEIGHT, 0, first_generation);
        SNTOComputerBridge<float> state = fabric.PinNumericRegion<float>(2, STATE, 0, first_generation);
        BOOST_REQUIRE(small_res.RawSpan());
        BOOST_REQUIRE(large.RawSpan());
        BOOST_REQUIRE(state.RawSpan());
        BOOST_TEST(!missing.RawSpan());
        BOOST_TEST(state.RawSpan()->size() == 4u);
        auto Index___ = [&](const float* ptr)
        {
            return reinterpret_cast<std::uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(fabric.NumericalStorage().data());
        };
        BOOST_TEST(Index___(small_res.RawSpan()->data()) == uint64_t{SMALL} * sizeof(uint64_t));
        BOOST_TEST(Index___(state.RawSpan()->data()) == uint64_t{2 * SMALL} * sizeof(uint64_t));
        BOOST_TEST(Index___(large.RawSpan()->data()) ==
            (uint64_t{2 * SMALL} + SchemaDefinition::REGION_ALIGNMENT_CELLS) * sizeof(uint64_t));
        (*small_res.RawSpan())[0] = 12.0f;
        (*large.RawSpan())[0] = 23.0f;
    }

    const CFC::FabricCache* original = fabric.GetFabricCache();
    --init.MaxNumericalCells;
    BOOST_TEST(!fabric.InitializeFabric(GROUPS, 1, init));
    BOOST_TEST(fabric.GetFabricCache() == original);
    
    std::vector<uint64_t> snapshot(original->SlabCellCount_);
    BOOST_REQUIRE(fabric.SaveFabric(snapshot));
    TemporaryCheckpoint checkpoint;
    BOOST_REQUIRE(CheckpointFormat::WriteCheckpointToDisk(checkpoint.Path, checkpoint.Id, 1, snapshot));
    CheckpointFormat::FabricCheckpoint image;
    BOOST_REQUIRE(image.Open(checkpoint.Path, snapshot.size()));
    CheckpointFormat::RegionRef referance{};
    referance.Id = checkpoint.Id;
    referance.ByteOffset = (original->SegmentPoolBegin_ + 2 * SMALL + SchemaDefinition::REGION_ALIGNMENT_CELLS) * sizeof(uint64_t);
    referance.ByteCount = 2 * sizeof(float);
    referance.Slot = 2;
    referance.Generation = first_generation;
    referance.Column = WEIGHT;
    referance.Type = SchemaDefinition::DataTypeOfMacroColumn::FLOAT32_T;
    referance.Height = 1;
    referance.Width = 2;
    BOOST_TEST(image.Validate(referance));
    referance.ByteOffset -= SMALL * sizeof(uint64_t);
    BOOST_TEST(!image.Validate(referance));

    const uint64_t layout_begin = original->SlotLayoutTableBegin();
    const CFC::DetachFabric raw = fabric.DetachFabric();
    BOOST_REQUIRE(static_cast<bool>(raw));
    PackedCellStorage backing(raw.Slab_, raw.CellCount_, RawPackedCellAllocator{}, true);
    uint64_t& numerical_offset = raw.Slab_[layout_begin + (2 * CFC::SLOT_LAYOUT_CELLS)];
    numerical_offset -= SMALL;
    BOOST_TEST(!fabric.AttachFabric(raw.Slab_, raw.CellCount_));
    numerical_offset += SMALL;
    BOOST_REQUIRE(fabric.AttachFabric(raw.Slab_, raw.CellCount_, raw.Ownership_));
    (void)backing.Relese();
    SNTOComputerBridge<float> restore = fabric.PinNumericRegion<float>(2, WEIGHT, 0, first_generation);
    BOOST_REQUIRE(restore.RawSpan());
    BOOST_TEST((*restore.RawSpan())[0] = 23.0f);
}

BOOST_AUTO_TEST_CASE(layout_planning_rejects_impossible_totals_without_backing)
{
    CFC::FabricCache cache{};
    uint64_t cells{};
    std::array invalid = GROUPS;
    // The maximum representable slot count is valid; the sentinel is an index,
    // not a count. No backing storage is allocated by this planner.
    invalid[0].SlotCount = UINT32_MAX - 1u;
    BOOST_REQUIRE(StorageAllocationDef::PlanSlotLayouts(invalid, cache, cells));
    BOOST_TEST(cache.CountOfAPC_ == UINT32_MAX);
    BOOST_TEST(cells == uint64_t{UINT32_MAX - 1u} * SMALL + LARGE);
    invalid[0].SlotCount = UINT32_MAX;
    BOOST_TEST(!StorageAllocationDef::PlanSlotLayouts(invalid, cache, cells));
    invalid[0].SlotCount = UINT32_MAX - 1u;
    invalid[0].CellCapacity = UINT32_MAX - (UINT32_MAX % SchemaDefinition::REGION_ALIGNMENT_CELLS);
    BOOST_TEST(!StorageAllocationDef::PlanSlotLayouts(invalid, cache, cells));
    invalid = GROUPS;
    invalid[1].RegionMask = 0;
    BOOST_TEST(!StorageAllocationDef::PlanSlotLayouts(invalid, cache, cells));
    invalid = GROUPS;
    invalid[1].CellCapacity += 1;
    BOOST_TEST(!StorageAllocationDef::PlanSlotLayouts(invalid, cache, cells));
}

BOOST_AUTO_TEST_CASE(edge_free_fabric_skips_relation_and_retire_slots)
{
    using Result = AdaptivePackedCellContainer::MutationResult;
    constexpr FabricSegments H = FabricSegments::VALUE_PARENT_EDGE_TABLE_H;
    constexpr FabricSegments V = FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V;
    constexpr std::array groups{CFC::SlotLayoutGroup{3, SMALL, 1, ADS::RegionBit(WEIGHT)}};
    APCFinilizer graph;
    APCFinilizer plain;
    BOOST_REQUIRE(graph.InitializeFabric(groups, 2));
    BOOST_REQUIRE(plain.InitializeFabric(groups, 0));
    BOOST_TEST(plain.GetFabricCache()->EdgeTableRecordWidth_ == 0);
    BOOST_TEST(plain.GetFabricCache()->MatrixViewTableBeginIndex_ < 
        (graph.GetFabricCache()->MatrixViewTableBeginIndex_));
    BOOST_TEST(plain.NumericalStorage().size() == graph.NumericalStorage().size());
    SchemaDefinition::RegionSchemaTable table{};
    SchemaDefinition::MakeDisabledSchemaTable(table);
    SetRegion(table, WEIGHT, 2);
    AdaptivePackedCellContainer parent, other_parent, child;
    BOOST_REQUIRE(plain.CreateAPC(parent, table));
    BOOST_REQUIRE(plain.CreateAPC(other_parent, table));
    BOOST_REQUIRE(plain.CreateAPC(child, table));
    BOOST_CHECK(child.AddParent(parent, H) == Result::UNSUPPORTED);
    BOOST_CHECK(child.RemoveParent(parent, V) == Result::UNSUPPORTED);
    BOOST_CHECK(child.ReplaceParent(parent, other_parent, H) == Result::UNSUPPORTED);

    const uint32_t retired_generation = child.GetAPCCache()->CurrentGeneration_;
    {
        SNTOComputerBridge<float> view = plain.PinNumericRegion<float>(2, WEIGHT, 0, retired_generation);
        BOOST_REQUIRE(view.RawSpan());
        (*view.RawSpan())[0] = 99.0f;
    }
    BOOST_REQUIRE(child.Retire());
    BOOST_REQUIRE(plain.CreateAPC(child, table));
    BOOST_TEST(child.GetThisSlotIdx() == 2u);
    BOOST_TEST(child.GetAPCCache()->CurrentGeneration_ != retired_generation);
    AdaptivePackedCellContainer stale;
    BOOST_TEST(!plain.OpenAPC(2, retired_generation, stale));
    {
        SNTOComputerBridge<float> view = plain.PinNumericRegion<float>(2, WEIGHT, 0, 
            child.GetAPCCache()->CurrentGeneration_);
        BOOST_REQUIRE(view.RawSpan());
        BOOST_TEST((*view.RawSpan())[0] == 0.0f);
    }

    const CFC::DetachFabric raw = plain.DetachFabric();
    BOOST_REQUIRE(static_cast<bool>(raw));
    PackedCellStorage backing(raw.Slab_, raw.CellCount_, RawPackedCellAllocator{}, true);
    BOOST_REQUIRE(plain.AttachFabric(raw.Slab_, raw.CellCount_, raw.Ownership_));
    (void)backing.Relese();
    BOOST_TEST(!plain.GetFabricCache()->HasRelationDomains());
}

BOOST_AUTO_TEST_CASE(ranked_axes_share_acyclic_order_and_respect_model_ownership)
{
    using MR = AdaptivePackedCellContainer::MutationResult;
    constexpr FabricSegments H = FabricSegments::VALUE_PARENT_EDGE_TABLE_H;
    constexpr FabricSegments V = FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V;
    constexpr std::array ranks{1u, 2u, 0u, 3u};
    constexpr std::array groups{CFC::SlotLayoutGroup{4, SMALL, 1, ADS::RegionBit(WEIGHT)}};

    GMI::BuildModelDescriptionIndivisually another_model{};
    another_model.Instance = 1;
    another_model.Model = GMI::ModelRepresentation::GHGF_GRAPH;
    another_model.Layers = {{0, 1, {{3, 0 , 1}}}};
    GMI::ModelIRBuildStorage storage;
    BOOST_REQUIRE(storage.Build(std::span{&another_model, 1}, 4));
    CFC::FabricInitConf init{};
    init.ModelDescription = storage.View();
    init.SlotDAGRanks = ranks;

    APCFinilizer fabric;
    BOOST_REQUIRE(fabric.InitializeFabric(groups, 1, init));
    std::array<AdaptivePackedCellContainer, 4> slots;
    SchemaDefinition::RegionSchemaTable table{};
    SchemaDefinition::MakeDisabledSchemaTable(table);
    SetRegion(table, WEIGHT, 2);
    for (uint32_t s = 0; s < slots.size(); s++) 
    {
        table[static_cast<size_t>(WEIGHT)].ModelInstance = s == 3 ? 1 : 0;
        BOOST_REQUIRE(fabric.CreateAPC(slots[s], table));
    }
    BOOST_CHECK(slots[0].AddParent(slots[2], H) == MR::COMMITTED);
    BOOST_CHECK(slots[1].AddParent(slots[0], V) == MR::COMMITTED);
    BOOST_CHECK(slots[2].AddParent(slots[1], H) == MR::INVALID);
    BOOST_CHECK(slots[3].AddParent(slots[2], H) == MR::INVALID);
    BOOST_TEST(slots[0].FindParent(H, 0).GetThisSlotIdx() == 2u);
    BOOST_TEST(slots[1].FindParent(V, 0).GetThisSlotIdx() == 0u);

    const uint64_t layout_begin = fabric.GetFabricCache()->SlotLayoutTableBegin();
    const CFC::DetachFabric raw = fabric.DetachFabric();
    BOOST_REQUIRE(static_cast<bool>(raw));
    PackedCellStorage backing(raw.Slab_, raw.CellCount_, RawPackedCellAllocator{}, true);
    // APC handles retain their binding metadata while the Fabric is detached.
    // All DAG traversal entry points must reject access until it is attached.
    const uint32_t locator = EdgeBuilder::PackRelationLocator(0, 0, 1);
    BOOST_TEST(!slots[0].FindParent(H, 0).IsActiveAPC());
    BOOST_TEST(!slots[2].FindFirstChild(H).IsActiveAPC());
    BOOST_TEST(!slots[2].FindLastChild(H).IsActiveAPC());
    BOOST_TEST(!slots[2].FindNextChild(H, locator).IsActiveAPC());
    BOOST_TEST(!slots[2].FindPreviousChild(H, locator).IsActiveAPC());

    auto* rank_word = reinterpret_cast<std::byte*>(raw.Slab_ + layout_begin + CFC::SLOT_LAYOUT_CELLS) +
        offsetof(CFC::SlotLayoutRecord, DAGRank);
    const uint32_t wrong_rank = 0;
    std::memcpy(rank_word, &wrong_rank, sizeof(wrong_rank));
    BOOST_TEST(!fabric.AttachFabric(raw.Slab_, raw.CellCount_));
    std::memcpy(rank_word, &ranks[1], sizeof(ranks[1]));
    BOOST_REQUIRE(fabric.AttachFabric(raw.Slab_, raw.CellCount_, raw.Ownership_));
    (void)backing.Relese();
    BOOST_TEST(slots[1].FindParent(V, 0).GetThisSlotIdx() == 0u);
    BOOST_TEST(slots[2].FindFirstChild(H).GetThisSlotIdx() == 0u);
    BOOST_TEST(slots[2].FindLastChild(H).GetThisSlotIdx() == 0u);
    BOOST_TEST(!slots[2].FindNextChild(H, locator).IsActiveAPC());
    BOOST_TEST(!slots[2].FindPreviousChild(H, locator).IsActiveAPC());
}


BOOST_AUTO_TEST_SUITE_END()