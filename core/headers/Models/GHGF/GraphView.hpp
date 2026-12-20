// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../../SuperNovaComputeManager/Computer.hpp"

namespace BidirectionalInMemGraph::GMI 
{
    class ModelGraphView final 
    {
        APCFinilizer& Fabric_;
        GMI::ModelId Model_;

    public:
        using MutationResult = AdaptivePackedCellContainer::MutationResult;

        ModelGraphView(APCFinilizer& fabric, ModelId model) noexcept :
            Fabric_(fabric), Model_(model)
        {}

        ModelAPC* Assignment(uint32_t slot) const noexcept
        {
            return Fabric_.AssignedModel_(slot) == Model_ ? Fabric_.ModelAPC_(slot) : nullptr;
        }

        bool Before(uint32_t parent, uint32_t child) const noexcept
        {
            return Assignment(parent) && Assignment(child) &&
                Fabric_.SlotLayout_(parent).DAGRank < Fabric_.SlotLayout_(child).DAGRank;
        }

        uint32_t Rank(uint32_t slot) const noexcept {return Fabric_.SlotLayout_(slot).DAGRank;}

        bool Open(uint32_t slot, AdaptivePackedCellContainer& apc, APCUseScope& use) const noexcept
        {
            return Assignment(slot) && Fabric_.GetExistingAPC_(slot, apc, use);
        }

        EdgeBuilder::PRSpan Relations(FabricSegments domain, uint32_t slot) const noexcept
        {
            return Assignment(slot) ? Fabric_.EdgeRelationsPerSlot_(domain, slot) : EdgeBuilder::PRSpan{};
        }

        EdgeBuilder::PMSpan ParentMask(FabricSegments domain, uint32_t slot) const noexcept
        {
            return Assignment(slot) ? Fabric_.ParentMask_(domain, slot) : EdgeBuilder::PMSpan{};
        }

        HandleOfAPCStatic::ParentRowControl* ParentControl(FabricSegments domain, uint32_t slot) const noexcept
        {
            return Assignment(slot) ? Fabric_.ParentRowControl_(domain, slot) : nullptr;
        }

        bool ReadChildControl(FabricSegments domain, uint32_t slot, EdgeBuilder::EdgeData& data) const noexcept
        {
            return Assignment(slot) && Fabric_.ReadChildDomainControl_(domain, slot, data);
        }

        FabricToAPCLinker::SeqLockedOperation ReadParentMask(FabricSegments domain, uint32_t slot, 
            uint64_t& mask, uint32_t tries) const noexcept 
        {
            return Assignment(slot) ? 
                Fabric_.ReadCompiledDAGParentMask_(domain, slot, mask, tries) : 
                FabricToAPCLinker::SeqLockedOperation::NONE;
        }

        template<class T> 
        bool IsInternalBuffer(const T* data, size_t count) const noexcept
        {
            return Fabric_.IsInternalBuffer(data, count);
        }

        float* FloatCells(uint32_t slot, uint32_t offset) const noexcept
        {
            return Assignment(slot) ? Fabric_.RegionT_<float>(slot, offset) : nullptr;
        }

        MutationResult Mutate(EdgeBuilder::StructureOperation operation, EdgeBuilder::ParentIDGeneration old_parent, 
            EdgeBuilder::ParentIDGeneration new_parent, EdgeBuilder::ParentIDGeneration child, FabricSegments domain,
            DAGMutationConf::ConditionalParentPublication& publication, uint32_t tries) noexcept
        {
            using OP = EdgeBuilder::StructureOperation;
            if (!Assignment(child.Slot)) return MutationResult::INVALID;
            switch (operation) 
            {
                case OP::ADD_PARENT:
                    if(!Before(new_parent.Slot, child.Slot)) return MutationResult::INVALID;
                    return Fabric_.AddParentRelation_(new_parent.Slot, new_parent.Generation, child.Slot,
                        child.Generation, domain, &publication, tries);

                case OP::REMOVE_PARENT:
                    if (!Before(old_parent.Slot, child.Slot)) return MutationResult::INVALID;
                    return Fabric_.RemoveParentRelation_(old_parent.Slot, old_parent.Generation, child.Slot, 
                        child.Generation, domain, &publication, tries);
                
                case OP::REPLACE_PARENT:
                    if (!Before(old_parent.Slot, child.Slot) || !Before(new_parent.Slot, child.Slot)) 
                        return MutationResult::INVALID;
                return Fabric_.ReplaceParentRelation_(old_parent.Slot, old_parent.Generation, new_parent.Slot, new_parent.Generation,
                    child.Slot, child.Generation, domain, &publication, tries);
            }
            return MutationResult::INVALID;
        }
    };
}