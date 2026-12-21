// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../RecurrentStorage.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
namespace {
    constexpr MacroColumnOfAPC WEIGHT_REGION = MacroColumnOfAPC::WEIGHT_SLOT;
    constexpr SD::DataTypeOfMacroColumn FLOAT32 = SD::DataTypeOfMacroColumn::FLOAT32_T;

    size_t ProvisionedCount(std::span<const RecurrentParameterRegion> parameters)
    {
        return std::ranges::count_if(parameters, [](const RecurrentParameterRegion& param){
            return !param.Initial.empty();
        });
    }
}

    RecurrentFabricPlan RecurrentStorage::Plan(std::span<const RecurrentParameterRegion> parameters, 
        GMI::ModelId instance, std::span<const uint32_t> slots) 
    {
        Require(GMI::IsModelIdValid(instance) && slots.size() == ProvisionedCount(parameters) && 
            !slots.empty(), "Invalid recurrent Fabtric owner or slot count");
        RecurrentFabricPlan plan;
        GMI::BuildModelDescriptionIndivisually& model = plan.Model;
        model.Instance = instance;
        model.Model = GMI::ModelRepresentation::DENSE_TENSOR_STATE;
        model.StructuralADaptationAllowed = true;
        DenseModelDynamics metadata;
        std::unordered_set<uint32_t> seen;
        auto Ok___ = [&](uint64_t n, bool can_be_equal)noexcept -> bool
        {
            return can_be_equal ? n <= ADS::APC_INDEX_BOUND_SENTINAL : n < ADS::APC_INDEX_BOUND_SENTINAL;
        };
        for (size_t id = 0; id < parameters.size(); id++) 
        {
            const RecurrentParameterRegion& parameter = parameters[id];
            if (parameter.Initial.empty()) continue;
            const uint32_t slot = slots[plan.APCs.size()];
            Require(slot < ADS::APC_INDEX_BOUND_SENTINAL && seen.insert(slot).second && 
                Ok___(parameter.Rows, true) && Ok___(parameter.Columns, true) &&
                Ok___(parameter.Layer, false) && Ok___(parameter.Initial.size(), true) &&
                Elements(parameter.Rows, parameter.Columns) == parameter.Initial.size(),
                "Recurrent APC parameter geometry exceeds fabric limits"
            );

            const uint32_t layer = static_cast<uint32_t>(parameter.Layer);
            if (model.Layers.size() <= layer) model.Layers.resize(size_t{layer} + 1);
            LayerBuildDescription& assignment = model.Layers[layer];
            const uint32_t binding = static_cast<uint32_t>(assignment.APCs.size());
            assignment.APCs.push_back({.Slot = slot});
            assignment.MaxAllowedAPCs = static_cast<uint32_t>(assignment.APCs.size());

            RecurrentFabricPlan::APC apc{.Slot = slot, .ParameterIndex = id, .Schema = {}};
            SD::MakeDisabledSchemaTable(apc.Schema);
            SD::RegionSchemaRecord& schema = apc.Schema[static_cast<size_t>(WEIGHT_REGION)];
            schema.Dtype = FLOAT32;
            schema.Protocol = SD::SchemaProtocols::PRIVATE_REGION;
            schema.Flags = SD::SchemaFlags::NONE;
            schema.ModelInstance = instance;
            schema.MatrixHeight = static_cast<uint32_t>(parameter.Rows);
            schema.MatrixWidth = static_cast<uint32_t>(parameter.Rows);
            Require(SD::SealDesiredSchema(schema), "Invalid recurrent APC region schema.");
            Require(schema.CellCount <= (ADS::APC_INDEX_BOUND_SENTINAL - SD::REGION_ALIGNMENT_CELLS), 
                "Recurrent apc cell capacity cannot be alligned");
            apc.CellCapacity = std::max<uint32_t>(MINIMUM_APC_CELL_COUNT, SD::AlignRegionCells(schema.CellCount));
            metadata.Tensors.push_back({parameter.Name, TensorRole::Parameter, FLOAT32, layer,
                {schema.MatrixHeight, schema.MatrixWidth}, 
                {{binding, WEIGHT_REGION, 0, 0, static_cast<uint32_t>(parameter.Initial.size())}}
            });
            plan.APCs.push_back(std::move(apc));
        }
        model.Configuration = metadata.Encode();
        return plan;
    }
}