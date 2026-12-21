// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph 
{
    void ModelToFabricLinker::WriteModelDirectory_(const GMI::ModelIR& ir, std::byte* directory) noexcept
    {
        const auto copy = [&directory]<class T>(std::span<const T> values) noexcept
        {
            if (!values.empty())
            {
                std::memcpy(directory, values.data(), values.size_bytes());
                directory += values.size_bytes();
            }
        };
        copy(ir.Description);
        copy(ir.Dependencies);
        copy(ir.Layers);
        copy(ir.LayerAPCs);
        if (!ir.Dynamics.empty())
            std::memcpy(directory, ir.Dynamics.data(), ir.Dynamics.size());
    }

    bool ModelToFabricLinker::ValidateLayer_(const GMI::ModelIR& ir, std::vector<GMI::SlotAssignment>& assignments) noexcept
    {
        try 
        {
            if (std::ranges::any_of(ir.Layers, [](const GMI::LayerDescription& layer){
                return  layer.APCCount != UNSIGNED_ZERO;
            })) assignments.resize(FabCache_->CountOfAPC_);
        } catch (...) 
        {
            return false;
        }

        for (const GMI::IndividualModelDescription& dsc : ir.Description) 
        {
            for (uint32_t i = 0; i < dsc.LayerCount; i++) 
            {
                const GMI::LayerDescription& layer = ir.Layers[dsc.FirstLayer + i];
                for (uint32_t p = 0; p < layer.APCCount; p++) 
                {
                    const uint32_t record = layer.FirstAPCRecord + p;
                    const GMI::ModelAPC& model = ir.LayerAPCs[record];
                    GMI::SlotAssignment& assignment = assignments[model.Slot];
                    const GMI::ModelId reserved = SlotLayout_(model.Slot).ReservedFor;
                    if (assignment.Owner != GMI::NO_MODEL ||
                        (reserved != GMI::NO_MODEL && reserved != dsc.Instance)) return false;
                    assignment = {record, static_cast<GMI::ModelId>(dsc.Instance)};
                    const uint64_t* cell = GetAPCGenerationPtr_(model.Slot);
                    if (!cell) return false;
                    const HAS::ControlValues control = HAS::ReadControlCell(*cell);
                    HAS::LifeCycleControl state{};
                    if (
                        ReadAPCStateAtomically_(model.Slot, state) != SeqLockedOperation::FOUND ||
                        (
                            model.Generation != UNSIGNED_ZERO &&
                            !HAS::IsGenerationValid(model.Generation)
                        ) ||
                        (
                            state.State == StateOfAPC::LIVE &&
                            model.Generation != control.Generation
                        )
                    ) 
                    {
                        return false;
                    }

                    for (const SD::RegionSchemaRecord& schema : MatrixViewRow(model.Slot)) 
                    {
                        if (
                            !SD::HasSchemaFlag(schema.Flags, SD::SchemaFlags::REGION_DISABLED) &&
                            schema.ModelInstance != dsc.Instance
                        ) 
                        {
                            return false;
                        }
                    }
                }
            }
        }

        return true;
    }


    bool ModelToFabricLinker::ValidateModelRelations_(
        const std::vector<GMI::SlotAssignment>& assignments
    ) noexcept
    {
        if (!FabCache_->HasRelationDomains()) return true;
        const auto owner = [&](uint32_t slot, const CFC::SlotLayoutRecord& layout) {
            if (!assignments.empty() && assignments[slot].Owner != GMI::NO_MODEL)
            {
                return assignments[slot].Owner;
            }
            return layout.ReservedFor;
        };

        for (uint32_t child = 0; child < FabCache_->CountOfAPC_; ++child)
        {
            const CFC::SlotLayoutRecord child_layout = SlotLayout_(child);
            const GMI::ModelId child_owner = owner(child, child_layout);
            for (const FabricSegments domain : {
                FabricSegments::VALUE_PARENT_EDGE_TABLE_H, FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V})
            {
                for (const EdgeBuilder::ParentRelation& relation : EdgeRelationsPerSlot_(domain, child))
                {
                    if (EdgeBuilder::IsEmpty(relation)) continue;
                    const uint32_t parent = relation.Parent.Slot;
                    if (parent >= FabCache_->CountOfAPC_ || !HAS::IsGenerationValid(relation.Parent.Generation)) return false;
                    const CFC::SlotLayoutRecord parent_layout = SlotLayout_(parent);
                    if (parent_layout.DAGRank >= child_layout.DAGRank ||
                        owner(parent, parent_layout) != child_owner)
                    {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    GMI::ModelId ModelToFabricLinker::AssignedModel_(uint32_t slot)const noexcept
    {
        if (slot < DisposableFCache___.SlotAssignments_.size() &&
            DisposableFCache___.SlotAssignments_[slot].Owner != GMI::NO_MODEL)
        {
            return DisposableFCache___.SlotAssignments_[slot].Owner;
        }
        return SlotLayout_(slot).ReservedFor;
    }
}
