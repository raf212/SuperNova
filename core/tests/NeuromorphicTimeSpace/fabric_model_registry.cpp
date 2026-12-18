// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>
#include <boost/test/unit_test.hpp>

using namespace BidirectionalInMemGraph;
using SD = SchemaDefinition;
using CFC = CoreOfFabricCoordinator;
using RES = APCFinilizer::ReservedAPCResult;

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

BOOST_AUTO_TEST_CASE(noncontiguous_assignments_survive_format_v4_detach_and_attach)
{
    GMI::BuildModelDescriptionIndivisually first{};
    first.Instance = 1;
    first.Model = GMI::ModelRepresentation::GHGF_GRAPH;
    first.Layers = {{0, 2, {{2, 0, 21}}}};

    GMI::BuildModelDescriptionIndivisually second{};
    second.Instance = 2;
    second.Model = GMI::ModelRepresentation::GHGF_GRAPH;
    second.Layers = {{0, 1, {{3, 0, 30}}}, {1, 1, {{0, 0, 31}}}};;

    const std::array models{first, second};
    GMI::ModelIRBuildStorage storage;
    BOOST_REQUIRE(storage.Build(models, 4));
    CFC::FabricInitConf init{};
    init.ModelDescription = storage.View();
    SD::FabricRegionConfig layout{};
    layout.ActiveRegionMask = ADS::RegionBit(MWS);
    layout.BatchCapacity = 1;

    ObservedFabric fabric;
    BOOST_REQUIRE(fabric.InitializeFabric(4, MINIMUM_APC_CELL_COUNT, layout, 1, init));
    const std::array<GMI::ModelId, 4> owners{2, 0, 1, 2};
    for (uint32_t s = 0; s < owners.size(); s++) 
    {
        BOOST_TEST(fabric.AssignedModel_(s) == owners[s]);
        AdaptivePackedCellContainer handle;
        BOOST_REQUIRE(fabric.CreateAPC(handle, SchemaFor(owners[s])));
        BOOST_TEST(handle.GetThisSlotIdx() == s);
        const GMI::ModelAPC* assignment = fabric.ModelAPC_(s);
        if (owners[s] == GMI::NO_MODEL) 
        {
            BOOST_TEST(assignment == nullptr);
        }
        else
        {
            BOOST_REQUIRE(assignment);
            BOOST_TEST(assignment->Generation == handle.GetAPCCache()->CurrentGeneration_);
        }
    }
    
    // A caller can supply an IR view directly, bypassing Build() validation.
    storage.APCRecords.front().Slot = 0;
    BOOST_TEST(!fabric.InitializeFabric(4, MINIMUM_APC_CELL_COUNT, layout, 1, init));
    BOOST_TEST(fabric.AssignedModel_(2) == 1u);
    BOOST_REQUIRE(fabric.ModelAPC_(0));
    BOOST_TEST(fabric.ModelAPC_(0)->Role == 31u);

    const CFC::DetachFabric image = fabric.DetachFabric();
    BOOST_REQUIRE(image.Slab_);
    BOOST_TEST(fabric.AssignedModel_(0) == GMI::NO_MODEL);
    BOOST_TEST(fabric.ModelAPC_(0) == nullptr);
    ObservedFabric restored;
    const bool attached = restored.AttachFabric(image.Slab_, image.CellCount_, image.Ownership_);
    if (!attached) RawPackedCellAllocator{}.Free(image.Slab_, image.CellCount_);
    BOOST_REQUIRE(attached);
    BOOST_TEST(restored.GetFabricCache()->FormateVersion_ == 4u);
    for (uint32_t s = 0; s < owners.size(); s++) 
    {
        BOOST_TEST(restored.AssignedModel_(s) == owners[s]);
    }
    BOOST_REQUIRE(restored.ModelAPC_(0));
    BOOST_TEST(restored.ModelAPC_(0)->Role == 31u);
    BOOST_TEST(restored.AssignedModel_(UINT32_MAX) == GMI::NO_MODEL);
}

BOOST_AUTO_TEST_CASE(reserved_slots_require_their_owner_and_survive_restore)
{
    std::array<GMI::BuildModelDescriptionIndivisually, 2> models{};
    models[0].Instance = 1;
    models[0].Model = GMI::ModelRepresentation::GHGF_GRAPH;
    models[1].Instance = 2;
    models[1].Model = GMI::ModelRepresentation::GHGF_GRAPH;
    models[1].Layers = {{0, 2, {{2, 0, 5}}}};

    GMI::ModelIRBuildStorage model_storage;
    BOOST_REQUIRE(model_storage.Build(models, 3));
    CFC::FabricInitConf init{};
    init.ModelDescription = model_storage.View();
    constexpr uint32_t cells = MINIMUM_APC_CELL_COUNT;
    constexpr uint16_t mask = ADS::RegionBit(MWS);
    constexpr std::array groups{
        CFC::SlotLayoutGroup{1, cells, 1, mask, 1},
        CFC::SlotLayoutGroup{1, cells * 2, 1, mask, 2},
        CFC::SlotLayoutGroup{1, cells, 1, mask}
    };

    ObservedFabric fabric;
    BOOST_REQUIRE(fabric.InitializeFabric(groups, 0, init));
    BOOST_TEST(fabric.AssignedModel_(0) == 1u);
    BOOST_TEST(fabric.AssignedModel_(1) == 2u);
    BOOST_TEST(fabric.ModelAPC_(1) == nullptr);

    AdaptivePackedCellContainer first, second;
    // Slot 2 is an ordinary (non-reserved) assignment of model 2.
    AdaptivePackedCellContainer assigned;
    BOOST_REQUIRE(fabric.CreateAPC(assigned, SchemaFor(2)));
    BOOST_TEST(assigned.GetThisSlotIdx() == 2u);
    // With the only ordinary slot occupied, generic allocation must
    // not consume either model's reserved slot.
    BOOST_REQUIRE(!fabric.CreateAPC(first, SchemaFor(2)));
    BOOST_CHECK(fabric.OpenReservedAPC(2, first, 0, SchemaFor(2)) == RES::Invalid);
    
    SD::RegionSchemaTable invalid = SchemaFor(1);
    invalid[static_cast<size_t>(MWS)].MatrixWidth = cells * 16;
    BOOST_CHECK(fabric.OpenReservedAPC(1, first, 0, invalid) == RES::Failed);
    BOOST_REQUIRE(fabric.OpenReservedAPC(1, first, 0, SchemaFor(1)) == RES::Opened);
    BOOST_CHECK(fabric.OpenReservedAPC(1, second, 0, SchemaFor(1)) == RES::Unavaliavle);
    BOOST_TEST(!fabric.RetireReservedAPC(2, first));
    BOOST_TEST(!first.Retire());
    const uint32_t first_generation = first.GetAPCCache()->CurrentGeneration_;
    BOOST_REQUIRE(fabric.RetireReservedAPC(1, first));
    BOOST_REQUIRE(fabric.OpenReservedAPC(1, first, 0, SchemaFor(1)) == RES::Opened);
    BOOST_TEST(first.GetAPCCache()->CurrentGeneration_ != first_generation);

    const CFC::DetachFabric raw = fabric.DetachFabric();
    BOOST_REQUIRE(static_cast<bool>(raw));
    PackedCellStorage backing(raw.Slab_, raw.CellCount_, RawPackedCellAllocator{}, true);
    BOOST_REQUIRE(fabric.AttachFabric(raw.Slab_, raw.CellCount_, raw.Ownership_));
    (void)backing.Relese();
    BOOST_REQUIRE(fabric.OpenReservedAPC(2, second, 1, SchemaFor(2)) == RES::Opened);
    BOOST_TEST(second.GetThisSlotIdx() == 1u);
    BOOST_REQUIRE(fabric.ModelAPC_(2));
    BOOST_TEST(fabric.ModelAPC_(2)->Role == 5u);
}


// TODO: Enable when ModelToFabricLinker::InstallModel has a definition.
// A Boost disabled decorator alone does not eliminate unresolved linker symbols.
#if 0
BOOST_AUTO_TEST_CASE(online_installation_preserves_live_pointers_and_reserved_ownership)
{
    using CFC = CoreOfFabricCoordinator;
    using Install = GMI::ModelInstallResult;
    GMI::BuildModelDescriptionIndivisually first{};
    first.Instance = 1;
    first.Model = GMI::ModelRepresentation::GHGF_GRAPH;
    first.Layers = {{0, 1, {{0, 0, 15}}}};
    GMI::ModelIRBuildStorage initial;
    BOOST_REQUIRE(initial.Build(std::span{&first, 1}, 2));

    CFC::FabricInitConf init{};
    init.ModelDescription = initial.View();
    init.MaxModelCount = 2;
    init.ModelDirectoryCapacityCells = 256;
    constexpr uint32_t cells = MINIMUM_APC_CELL_COUNT;
    constexpr uint16_t mask = ADS::RegionBit(MWS);
    constexpr std::array groups{
        CFC::SlotLayoutGroup{1, cells, 1, mask},
        CFC::SlotLayoutGroup{1, cells * 2, 1, mask, 2}
    };
    ObservedFabric fabric;
    BOOST_REQUIRE(fabric.InitializeFabric(groups, 0, init));
    AdaptivePackedCellContainer live, new_apc;
    BOOST_REQUIRE(fabric.CreateAPC(live, SchemaFor(1)));
    BOOST_CHECK(fabric.OpenReservedAPC(2, new_apc, 1, SchemaFor(2)) == RES::Invalid);

    GMI::BuildModelDescriptionIndivisually second{};
    second.Instance = 2;
    second.Model = GMI::ModelRepresentation::GHGF_GRAPH;
    second.Layers = {{0, 1, {{1, 0, 25}}}};
    const uint32_t generation = live.GetAPCCache()->CurrentGeneration_;
    float* data = nullptr;
    {
        auto view = fabric.PinNumericRegion<float>(0, MWS, 0, generation);
        BOOST_REQUIRE(view.RawSpan());
        data = view.RawSpan()->data();
        *data = 31.0f;
        BOOST_CHECK(fabric.InstallModel(second) == Install::Busy);
    }

    second.Layers[0].MaxAllowedAPCs = 1'000;
    BOOST_CHECK(fabric.InstallModel(second) == Install::NO_Capacity);
    BOOST_TEST(fabric.GetFabricCache()->ModelDiaphragm_.ModelCount_ == 1u);
    BOOST_TEST(fabric.ModelAPC_(1) == nullptr);
    second.Layers[0].MaxAllowedAPCs = 1;
    BOOST_CHECK(fabric.InstallModel(second) == Install::Installed);
    BOOST_CHECK(fabric.InstallModel(second) == Install::NO_IDS);
    BOOST_TEST(fabric.ModelAPC_(0)->Role == 15u);
    BOOST_TEST(fabric.ModelAPC_(0)->Generation == generation);
    {
        SNTOComputerBridge<float> view = fabric.PinNumericRegion<float>(0, MWS, 0, generation);
        BOOST_REQUIRE(view.RawSpan());
        BOOST_TEST(view.RawSpan()->data() == data);
        BOOST_TEST((*view.RawSpan())[0] == 31.0f);
    }
    BOOST_CHECK(fabric.OpenReservedAPC(2, new_apc, 1, SchemaFor(2)) == RES::Opened);
    BOOST_TEST(fabric.ModelAPC_(1)->Role == 25u);
    BOOST_TEST(fabric.ModelAPC_(1)->Generation == new_apc.GetAPCCache()->CurrentGeneration_);
}

#endif

BOOST_AUTO_TEST_CASE(dense_sessions_use_owned_reserves_on_the_same_mixed_fabric)
{
    using CFC = CoreOfFabricCoordinator;
    using Schema = SchemaDefinition;
    using namespace GMI::Dense;
    DenseModelDynamics ir;
    ir.TopologyFingerPrint = std::string(64, 'a');
    ir.Tensors = {{
        "weight", TensorRole::Parameter, Schema::DataTypeOfMacroColumn::FLOAT32_T, 0,
        {1, 1}, {{0, MWS, 0, 0, 1}}
    }};
    ir.Graph = OperatorGraph{{{OperatorKind::Linear, 0, 0}}, 1};
    std::array<GMI::BuildModelDescriptionIndivisually, 2> models{};
    for (uint32_t i = 0; i < models.size(); ++i)
    {
        models[i].Instance = i + 1;
        models[i].Model = GMI::ModelRepresentation::DENSE_TENSOR_STATE;
        models[i].StructuralADaptationAllowed = true;
        models[i].Configuration = ir.Encode();
        models[i].Layers = {{0, 2, {{i}}}};
    }
    GMI::ModelIRBuildStorage storage;
    BOOST_REQUIRE(storage.Build(models, 3));
    CFC::FabricInitConf init{};
    init.ModelDescription = storage.View();
    constexpr uint32_t cells = MINIMUM_APC_CELL_COUNT;
    constexpr uint16_t mask = ADS::RegionBit(MWS);
    constexpr std::array groups{
        CFC::SlotLayoutGroup{1, cells, 1, mask},
        CFC::SlotLayoutGroup{1, cells * 2, 4, mask},
        CFC::SlotLayoutGroup{1, cells, 1, mask, 1}
    };
    auto fabric = std::make_shared<APCFinilizer>();
    BOOST_REQUIRE(fabric->InitializeFabric(groups, 0, init));
    std::array<AdaptivePackedCellContainer, 3> slots;
    BOOST_REQUIRE(fabric->CreateAPC(slots[0], SchemaFor(1)));
    BOOST_REQUIRE(fabric->CreateAPC(slots[1], SchemaFor(2)));
    BOOST_REQUIRE(fabric->OpenReservedAPC(1, slots[2], 2, SchemaFor(1)) ==
        APCFinilizer::ReservedAPCResult::Opened);

    std::array<DenseBlock, 3> blocks;
    for (uint32_t slot = 0; slot < slots.size(); ++slot)
    {
        const uint32_t generation = slots[slot].GetAPCCache()->CurrentGeneration_;
        auto weight = fabric->PinNumericRegion<float>(slot, MWS, 0, generation);
        BOOST_REQUIRE(weight.RawSpan());
        (*weight.RawSpan())[0] = static_cast<float>(slot + 1);
        blocks[slot] = {slot + 1, {slot + 10}, {{slot, generation}},
            {{0, true, {1}, {{slot, MWS, 0, 0, 0, 1, 1, 1}}, {}}}};
    }

    DenseMutationConfig first_config;
    first_config.Blocks = {blocks[0], blocks[2]};
    first_config.Layers = {{blocks[0].Id}};
    first_config.MaxDeviceSegments = 2;
    first_config.ForceCpu = true;

    DenseMutationConfig second_config = first_config;
    second_config.Blocks[0] = blocks[1];
    second_config.Layers = {{blocks[1].Id}};
    DenseMutationEngine first(fabric, 1, first_config);
    BOOST_CHECK_THROW(DenseMutationEngine(fabric, 2, second_config), std::invalid_argument);
    second_config.Blocks.pop_back();
    DenseMutationEngine second(fabric, 2, second_config);

    BOOST_CHECK(first.Prepare({1, 3, 5, {{blocks[2].Id, 0, 1}}}) == MutationStatus::Prepared);
    const auto read_only = [](const DensePass&) {};
    BOOST_CHECK(first.ExecuteCPU(1, PassAccess::Read, read_only) == PassStatus::Submitted);
    BOOST_CHECK(first.ExecuteCPU(1, PassAccess::Read, read_only) == PassStatus::Submitted);
    BOOST_CHECK(first.Advance() == MutationStatus::Published);
    BOOST_TEST(first.Model()->StructureRevision == 2u);
    BOOST_TEST(first.Model()->Assignments.front().size() == 2u);
    BOOST_TEST(second.Model()->StructureRevision == 1u);
    BOOST_CHECK(second.ExecuteCPU(1, PassAccess::Read, [](const DensePass& pass) {
        BOOST_REQUIRE(pass.Regions.size() == 1u);
        BOOST_TEST(*static_cast<const float*>(pass.Regions[0].Data) == 2.0f);
    }) == PassStatus::Submitted);
    (void)first.Finalize();
    BOOST_CHECK(second.ExecuteCPU(1, PassAccess::Read, read_only) == PassStatus::Submitted);
    (void)second.Finalize();
}

BOOST_AUTO_TEST_SUITE_END()