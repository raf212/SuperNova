#include <SuperNova>

namespace BidirectionalInMemGraph 
{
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

}