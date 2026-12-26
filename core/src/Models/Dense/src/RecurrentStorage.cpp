// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../RecurrentStorage.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
namespace {
    constexpr MacroColumnOfAPC WEIGHT_REGION = MacroColumnOfAPC::WEIGHT_SLOT;
    template<class Scalar>
    constexpr SD::DataTypeOfMacroColumn ParameterType = std::is_same_v<Scalar, double> ?
        SD::DataTypeOfMacroColumn::FLOAT64_T : SD::DataTypeOfMacroColumn::FLOAT32_T;

    template<class Scalar>
    size_t ProvisionedCount(std::span<const BasicRecurrentParameterRegion<Scalar>> parameters)
    {
        return std::ranges::count_if(parameters, [](const BasicRecurrentParameterRegion<Scalar>& param){
            return !param.Initial.empty();
        });
    }
}

    template<class Scalar>
    RecurrentFabricPlan BasicRecurrentStorage<Scalar>::Plan(std::span<const BasicRecurrentParameterRegion<Scalar>> parameters,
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
            const BasicRecurrentParameterRegion<Scalar>& parameter = parameters[id];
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
            schema.Dtype = ParameterType<Scalar>;
            schema.Protocol = SD::SchemaProtocols::PRIVATE_REGION;
            schema.Flags = SD::SchemaFlags::NONE;
            schema.ModelInstance = instance;
            schema.MatrixHeight = static_cast<uint32_t>(parameter.Rows);
            schema.MatrixWidth = static_cast<uint32_t>(parameter.Columns);
            Require(SD::SealDesiredSchema(schema), "Invalid recurrent APC region schema.");
            Require(schema.CellCount <= (ADS::APC_INDEX_BOUND_SENTINAL - SD::REGION_ALIGNMENT_CELLS), 
                "Recurrent apc cell capacity cannot be alligned");
            apc.CellCapacity = std::max<uint32_t>(MINIMUM_APC_CELL_COUNT, SD::AlignRegionCells(schema.CellCount));
            metadata.Tensors.push_back({parameter.Name, TensorRole::Parameter, ParameterType<Scalar>, layer,
                {schema.MatrixHeight, schema.MatrixWidth}, 
                {{binding, WEIGHT_REGION, 0, 0, static_cast<uint32_t>(parameter.Initial.size())}}
            });
            plan.APCs.push_back(std::move(apc));
        }
        model.Configuration = metadata.Encode();
        return plan;
    }

    template<class Scalar>
    BasicRecurrentStorage<Scalar>::BasicRecurrentStorage(Memory& memory, ComputerDetail::DenseMathBackend backend,
        std::span<const BasicRecurrentParameterRegion<Scalar>> parameters,
        std::shared_ptr<APCFinilizer> fabric, GMI::ModelId instance
    ) : Fabric_(std::move(fabric)), Views_(parameters.size()), Regions_(parameters.size())
    {
        using ComputerDetail::OneMathInfo;
        const bool standalone = !Fabric_;
        const size_t count = ProvisionedCount(parameters);
        Require(count && count < ADS::APC_INDEX_BOUND_SENTINAL, "Invalid recurrent APC count");
        if (standalone) 
        {
            instance = 1;
            std::vector<uint32_t> slots(count);
            std::iota(slots.begin(), slots.end(), 0);
            const RecurrentFabricPlan plan = Plan(parameters, instance, slots);
            GMI::ModelIRBuildStorage ir;
            Require(ir.Build(std::span{&plan.Model, size_t{1}}, static_cast<uint32_t>(count)),
                "Invalid Apc parameter ModelIR");
            std::vector<CFC::SlotLayoutGroup> groups;
            for (const RecurrentFabricPlan::APC& apc : plan.APCs)
            {
                groups.push_back({1, apc.CellCapacity, 1, ADS::RegionBit(WEIGHT_REGION), instance});
            }
            Fabric_ = std::make_shared<APCFinilizer>();
            Require(Fabric_->InitializeFabric(groups, 0, {.ModelDescription = ir.View()}),
                "Could not initialize the recurrent parameter fabric");
            for (const RecurrentFabricPlan::APC& entry : plan.APCs) 
            {
                AdaptivePackedCellContainer apc;
                Require(Fabric_->OpenReservedAPC(instance, apc, entry.Slot, 
                    entry.Schema) == APCFinilizer::ReservedAPCResult::Opened,
                    "Cound not provision a recurrent parameter APC."
                );
            }
        }

        std::vector<std::span<Scalar>> host(parameters.size());
        uint64_t total = 0;
        {
            ExclusiveLease admission = Fabric_->ExecutionGate().TryMaintenance();
            Require(bool(admission), "Recurrent binding needs a quicent fabric for admission");
            const ModelSnapshot installed = ModelRuntime(Fabric_.get()).InspectDenseModel(instance);
            Require(installed.DenseIR.Tensors.size() == count, "Recurrent tensor count differs from ModelIR");
            std::vector<uint32_t> slots;
            slots.reserve(count);
            for (size_t id = 0; id < parameters.size(); id++) 
            {
                const BasicRecurrentParameterRegion<Scalar>& parameter = parameters[id];
                const std::span<const Scalar> values = parameter.Initial;
                if (values.empty()) continue;
                const auto tensor = std::ranges::find(installed.DenseIR.Tensors, parameter.Name, &TensorDescription::Name);
                Require(tensor != installed.DenseIR.Tensors.end() && tensor->LayerIndex == parameter.Layer &&
                    tensor->Role == TensorRole::Parameter && tensor->DType == ParameterType<Scalar> &&
                    tensor->Shape.size() == 2 && tensor->Shape[0] == parameter.Rows && 
                    tensor->Shape[1] == parameter.Columns && tensor->Bindings.size() == 1, 
                    "Recurrent ModelIR tensor identity or shape differs from checkpoint");
                const TensorBindings& binding = tensor->Bindings.front();
                const ModelAPC& assignment = installed.Assignments.at(tensor->LayerIndex).at(binding.APCIndex);
                Require(binding.APCOffset == 0 && binding.TensorOffset == 0 && binding.ElementCount == values.size() &&
                    values.size() <= (FABRIC_CELL_SENTINAL - total), "Invalid recurrent physical binding.");
                SNTOComputerBridge<Scalar> pin = Fabric_->PinNumericRegion<Scalar>(assignment.Slot,
                    binding.Column, 0, assignment.Generation);
                const std::optional<std::span<Scalar>> cells = pin.RawSpan();
                Require(cells && cells->size() == values.size(), "Invalid recurrent APC parameter storage");
                if (standalone) std::ranges::copy(values, cells->begin());
                else Require(std::memcmp(cells->data(), values.data(), values.size_bytes()) == 0,
                    "Recurrent checkpoint parameter image differs from the shared fabric");
                host[id] = *cells;
                slots.push_back(assignment.Slot);
                Regions_[id].emplace(assignment.Slot, assignment.Generation);
                Require(values.size() <= SIZE_MAX / sizeof(Scalar) - total, "Recurrent storage exceeds address space");
                total += values.size();
            }
            Claim_.emplace(Fabric_->ClaimModelSlots(instance, slots));
            Require(bool(*Claim_), "The recurrent APCs are already claimed by another session");
        }

        if (OneMathInfo::IsGPU(backend)) 
        {
            const std::optional<sycl::device> device = ComputerDetail::OneMathInfo::FindGpu();
            Require(device.has_value(), "No compitable onemath gpu is availavle for recurrent training");
            Runtime_ = std::make_shared<ComputerDetail::RuntimeAcpp>(*device);
            Device_ = std::make_unique<ComputerDetail::ResidentDeviceRegion<Scalar>>(Runtime_);
            if (!Device_->Allocate(total)) throw std::bad_alloc{};
            memory.BindQueue(Runtime_->ComputeQueue);
        }

        uint64_t device_offset = 0;
        for (size_t id = 0;id < host.size(); id++) 
        {
            const std::span<Scalar> cells = host[id];
            if (cells.empty()) continue;
            Scalar* pointer = cells.data();
            if (Device_) 
            {
                Require(Device_->PrepareStage(cells, device_offset).has_value(), 
                    "Could not upload recurrent APC");
                pointer = Device_->Data() + device_offset;
                device_offset += cells.size();
            }
            Views_[id] = Memory::BorrowWritable(pointer, 1, cells.size(), cells.size(), cells.size(), backend);
        }
        Require(!Device_ || Device_->Wait(), "Could not complete recurrent apc uploads");
    }
    template class BasicRecurrentStorage<float>;
    template class BasicRecurrentStorage<double>;
}
