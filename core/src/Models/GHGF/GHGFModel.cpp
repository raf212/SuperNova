// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph
{ 

    bool GHGFModel::IsGHGFModelReady_() noexcept
    {
        return IsFabricActive() && GHGFCache_.ModelPrepared_;
    }

    float* GHGFModel::GHGFRegion_(uint32_t slot, uint32_t cell_offset) noexcept
    {
        return Graph_().FloatCells(slot, cell_offset);
    }

    float* GHGFModel::GHGFStateRow_(uint32_t slot, GM::GHGFStateRow row) noexcept
    {
        return GHGFRegion_(slot, GHGFCache_.StateCellOffset_) +
            static_cast<size_t>(row) * Profile_.BatchCapacity;
    }

    float* GHGFModel::GHGFErrorRow_(uint32_t slot, GM::GHGFErrorRow row) noexcept
    {
        return GHGFRegion_(slot, GHGFCache_.ErrorCellOffset_) +
            static_cast<size_t>(row) * Profile_.BatchCapacity;
    }

    float* GHGFModel::GHGFWeight_(uint32_t slot) noexcept
    {
        return GHGFRegion_(slot, GHGFCache_.WeightCellOffset_);
    }

    float* GHGFModel::FFRowGHGF_(uint32_t slot, GM::GHGFMessageFForward row) noexcept
    {
        return GHGFRegion_(slot, GHGFCache_.FFCellOffset_) +
            static_cast<size_t>(row) * Profile_.BatchCapacity;
    }

    float* GHGFModel::FBRowGHGF_(uint32_t slot, GM::GHGFMessageFBackward row) noexcept
    {
        return GHGFRegion_(slot, GHGFCache_.FBCellOffset_) +
            static_cast<size_t>(row) * Profile_.BatchCapacity;
    }

    void GHGFModel::InvalidateGHGFModel_() noexcept
    {
        GHGFCache_.ModelPrepared_ = false;
    }

    uint64_t GHGFModel::GHGFParentMask_(
        uint32_t slot, FabricSegments axis, uint32_t max_tries
    ) noexcept
    {
        uint64_t mask = UNSIGNED_ZERO;
        return Graph_().ReadParentMask(axis, slot, mask, max_tries) == SeqLockedOperation::FOUND ?
            mask : UNSIGNED_ZERO;
    }


    bool GHGFModel::GetGHGFNode_(
        uint32_t slot, GHGFNode& node, APCUseScope& use) noexcept
    {
        if (!Graph_().Open(slot, node, use))
        {
            return false;
        }
        node.GHGFFabric_ = this;
        if (!node.GHGFRole_().has_value())
        {
            use.Release();
            node.ReleseFabricBindingOnly_();
            node.GHGFFabric_ = nullptr;
            return false;
        }
        return true;
    }

    bool GHGFModel::ConnectGHGFParent(const GM::GHGFConnection& connection) noexcept
    {
        auto admission = Admit_();
        if (!admission) return false;
        GHGFNode parent, child;
        APCUseScope parent_use, child_use;
        if (IsGHGFModelReady_() && GHGFCache_.StructuralLearningActive_)
            return false;
        if (
            !GetGHGFNode_(connection.Parent, parent, parent_use) ||
            !GetGHGFNode_(connection.Child, child, child_use) ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(connection.Edge) ||
            !std::isfinite(connection.Coupling) ||
            parent.GHGFRole_() == GM::GHGFNodeRole::OBSERVATION
        )
        {
            return false;
        }
        
        if (
            child.GHGFRole_() == GM::GHGFNodeRole::OBSERVATION &&
            connection.Edge != FabricSegments::VALUE_PARENT_EDGE_TABLE_H 
        )
        {
            return false;
        }

        if (child.AddParent(parent, connection.Edge) != MutationResult::COMMITTED)
        {
            return false;
        }
        
        InvalidateGHGFModel_();

        const std::span<EdgeBuilder::ParentRelation> retations = Graph_().Relations(connection.Edge, connection.Child);
        for (uint32_t i = 0; i < Profile_.MaxDirectParentPerAxis; i++)
        {
            if (
                !EdgeBuilder::IsEmpty(retations[i]) &&
                retations[i].Parent.Slot == connection.Parent
            )
            {
                GHGFRegion_(connection.Child, GHGFCache_.WeightCellOffset_)[GM::CouplingIndex(connection.Edge, i, Profile_.MaxDirectParentPerAxis)] = connection.Coupling;
                return true;
            }
        }
        child.RemoveParent(parent, connection.Edge);
        return false;
    }


    bool GHGFModel::RemoveParent(const GM::GHGFConnection& connection) noexcept
    {
        auto admission = Admit_();
        if (!admission) return false;
        GHGFNode parent, child;
        APCUseScope parent_use, child_use;
        if (IsGHGFModelReady_() && GHGFCache_.StructuralLearningActive_)
            return false;
        if (
            !GetGHGFNode_(connection.Parent, parent, parent_use) ||
            !GetGHGFNode_(connection.Child, child, child_use) ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(connection.Edge)
        )
        {
            return false;
        }

        if (child.RemoveParent(parent, connection.Edge) != MutationResult::COMMITTED)
        {
            return false;
        }
        InvalidateGHGFModel_();
        return true;
    }

    std::optional<float> GHGFModel::GetGHGFParameter_(uint32_t slot, uint32_t index) noexcept
    {
        auto admission = Admit_();
        GHGFNode node;
        APCUseScope use;
        if (!admission || !GetGHGFNode_(slot, node, use) || index >= Profile_.ParameterCount)
        {
            return std::nullopt;
        }
        return GHGFRegion_(slot, GHGFCache_.WeightCellOffset_)[index];
    }

    bool GHGFModel::SetGHGFParameter_(
        uint32_t slot,
        uint32_t index,
        float value
    ) noexcept
    {
        using EI = GM::GHGFErrorValueIndexing;

        auto admission = Admit_();
        GHGFNode node;
        APCUseScope use;

        if (
            !admission || !GetGHGFNode_(slot, node, use) ||
            index >= Profile_.ParameterCount ||
            !std::isfinite(value)
        )
        {
            return false;
        }

        const std::optional<GM::GHGFNodeRole> role = node.GHGFRole_();

        if (!role.has_value())
        {
            return false;
        }

        if (role.value() == GM::GHGFNodeRole::OBSERVATION)
        {
            const uint32_t h_begin = GM::FIRST_COUPLING_INDEX;

            const uint32_t h_end =
                h_begin +
                static_cast<uint32_t>(
                    Profile_.MaxDirectParentPerAxis
                );

            const bool allowed =
                index == static_cast<uint32_t>(EI::TONIC_DRIFT) ||
                (
                    index >= h_begin &&
                    index < h_end
                );

            if (!allowed)
            {
                return false;
            }
        }

        GHGFWeight_(slot)[index] = value;
        return true;
    }

    void GHGFModel::ShutDownFabric() noexcept
    {
        Claim_.reset();
        if (PrivateFabric_ && Fabric_) Fabric_->ShutDownFabric();
        Fabric_.reset();
        ModelId_ = GMI::NO_MODEL;
        PrivateFabric_ = false;
        CreatedNodes_ = 0;
        ModelSlots_.clear();
        Schedule_.clear();
        GHGFCache_ = {};
    }

    bool GHGFModel::InitializeGHGFFabric(uint32_t slot_count, const GM::GHGFStorageProfile& profile) noexcept
    {
        if (IsFabricActive() || !slot_count || !GM::IsValidStoregeProfile(profile)) return false;
        try
        {
            GMI::BuildModelDescriptionIndivisually model{
                .Instance = 1, .Model = GMI::ModelRepresentation::GHGF_GRAPH,
                .StructuralADaptationAllowed = true, .Layers = {{}}
            };
            auto& assignments = model.Layers.front().APCs;
            assignments.resize(slot_count);
            for (uint32_t slot = 0; slot < slot_count; ++slot) assignments[slot].Slot = slot;
            GMI::ModelIRBuildStorage ir;
            if (!ir.Build(std::span{&model, size_t{1}}, slot_count)) return false;
            auto fabric = std::make_shared<APCFinilizer>();
            const CFC::SlotLayoutGroup group{slot_count, profile.RequiredAPCCells, profile.BatchCapacity,
                profile.ActiveRegionMask, 1};
            if (!fabric->InitializeFabric(std::span{&group, size_t{1}}, profile.MaxDirectParentPerAxis,
                {.ModelDescription = ir.View()})) return false;
            Fabric_ = std::move(fabric);
            ModelId_ = 1;
            PrivateFabric_ = true;
            Profile_ = profile;
            if (LoadAssignments_()) return true;
            ShutDownFabric();
        }
        catch (...) { return false; }
        return false;
    }

    bool GHGFModel::LoadAssignments_() noexcept
    {
        if (!IsFabricActive() || Fabric_->GetFabricCache()->MaxDirectParentsPerAxis_ !=
            Profile_.MaxDirectParentPerAxis) return false;
        const auto ir = GMI::GetModelIR(*Fabric_->GetFabricCache(), Fabric_->GetDisposableCache()->SlabBasePtr_);
        const auto model = ir.ModelView(ModelId_);
        if (!model || model.Description->Model != GMI::ModelRepresentation::GHGF_GRAPH ||
            std::ranges::any_of(ir.Dependencies, [&](const auto& dep) {
                return dep.Producer == ModelId_ || dep.Consumer == ModelId_;
            })) return false;
        try
        {
            for (uint32_t layer = 0; layer < model.Layers.size(); ++layer)
                for (const auto& apc : model.LayerAPCs(layer).Active) ModelSlots_.push_back(apc.Slot);
            Schedule_ = ModelSlots_;
            std::ranges::stable_sort(Schedule_, {}, [&](uint32_t slot) { return Graph_().Rank(slot); });
            return !Schedule_.empty();
        }
        catch (...) { return false; }
    }

    bool GHGFModel::CacheOffsets_() noexcept
    {
        using Column = MacroColumnOfAPC;
        if (ModelSlots_.empty()) return false;
        for (const auto& record : Fabric_->MatrixViewRow(ModelSlots_.front()))
        {
            switch (record.Region)
            {
            case Column::BOTTOM_UP_SLOT: GHGFCache_.FFCellOffset_ = record.CellOffset; break;
            case Column::TOP_DOWN_SLOT: GHGFCache_.FBCellOffset_ = record.CellOffset; break;
            case Column::STATE_SLOT: GHGFCache_.StateCellOffset_ = record.CellOffset; break;
            case Column::ERROR_SLOT: GHGFCache_.ErrorCellOffset_ = record.CellOffset; break;
            case Column::WEIGHT_SLOT: GHGFCache_.WeightCellOffset_ = record.CellOffset; break;
            default: return false;
            }
        }
        return true;
    }

    bool GHGFModel::ResetGHGFState() noexcept
    {
        auto admission = Admit_();
        if (!admission) return false;
        if (!IsGHGFModelReady_())
        {
            return false;
        }
        
        for (const uint32_t slot : ModelSlots_)
        {
            GHGFNode node;
            APCUseScope use;
            if (GetGHGFNode_(slot, node, use))
            {
                node.ResetAPCGHGFStateRegion_();
            }
        }
        return true;
    }

    bool GHGFModel::CreateNodeOfGHGF(
        GHGFNode& desired_apc,
        GM::GHGFNodeRole role
    ) noexcept
    {
        auto admission = Admit_();
        if (!admission || !IsFabricActive() || CreatedNodes_ >= ModelSlots_.size()) return false;
        auto schema = Profile_.DefaultSchemaTable;
        for (auto& record : schema)
            if (!SD::HasSchemaFlag(record.Flags, SD::SchemaFlags::REGION_DISABLED))
                record.ModelInstance = ModelId_;
        const auto result = Fabric_->OpenReservedAPC(ModelId_, desired_apc, ModelSlots_[CreatedNodes_], schema);
        if (result != APCFinilizer::ReservedAPCResult::Opened) return false;
        desired_apc.GHGFFabric_ = this;
        if (desired_apc.InitializeGHGFNode(role))
        {
            ++CreatedNodes_;
            return true;
        }

        Fabric_->RetireReservedAPC(ModelId_, desired_apc);
        desired_apc.GHGFFabric_ = nullptr;
        return false;
    }

    bool GHGFModel::ReadGHGFNodeIdentity_(
        uint32_t slot,
        GM::GHGFNodeRole& role,
        uint32_t& generation
    ) noexcept
    {
        GHGFNode node{};
        APCUseScope use{};
        if (!GetGHGFNode_(slot, node, use))
            return false;

        const std::optional<GM::GHGFNodeRole> maybe_role = node.GHGFRole_();
        if (!maybe_role.has_value())
            return false;

        role = maybe_role.value();
        generation = node.APCCache_.CurrentGeneration_;
        return HandleOfAPCStatic::IsGenerationValid(generation);
    }

    FabricToAPCLinker::SeqLockedOperation
    GHGFModel::ReadGHGFParentExecutionSnapshot_(
        uint32_t child,
        FabricSegments edge,
        GM::GHGFParentExecutionSnapshot& snapshot,
        uint32_t max_tries
    ) noexcept
    {
        using Operation = FabricToAPCLinker::SeqLockedOperation;

        snapshot = {};

        if (
            !IsGHGFModelReady_() ||
            !Graph_().Assignment(child) ||
            !CoreOfFabricCoordinator::IsValidEdgeTable(edge) ||
            max_tries == 0u
        )
        {
            return Operation::NONE;
        }

        const auto relations =
            Graph_().Relations(edge, child);

        const auto masks =
            Graph_().ParentMask(edge, child);

        HAS::ParentRowControl* const control =
            Graph_().ParentControl(edge, child);

        float* const weights = GHGFWeight_(child);

        if (
            !control ||
            masks.empty() ||
            !weights ||
            relations.size() !=
                Profile_.MaxDirectParentPerAxis
        )
        {
            return Operation::NONE;
        }

        for (uint32_t attempt = 0u;
            attempt < max_tries;
            ++attempt)
        {
            const HAS::ParentRowControl before =
                std::atomic_ref<const HAS::ParentRowControl>(
                    *control
                ).load(std::memory_order_acquire);

            if (!HAS::ValidParentControl(before))
            {
                return Operation::NONE;
            }

            if (before.Status == EB::EdgeStatus::RESERVED)
            {
                continue;
            }

            if (before.Status != EB::EdgeStatus::LIVE)
            {
                return Operation::NONE;
            }

            GM::GHGFParentExecutionSnapshot local{};
            local.RowSequence = before.SeqLock;
            local.ParentMask =
                std::atomic_ref<const EB::ParentMaskBlock>(
                    masks.front()
                ).load(std::memory_order_relaxed).Block;

            bool valid = true;

            for (uint32_t ordinal = 0u;
                ordinal < Profile_.MaxDirectParentPerAxis;
                ++ordinal)
            {
                if (!EB::MaskContains(local.ParentMask, ordinal))
                {
                    continue;
                }

                const EB::ParentIDGeneration parent =
                    std::atomic_ref<
                        const EB::ParentIDGeneration
                    >(
                        relations[ordinal].Parent
                    ).load(std::memory_order_relaxed);

                const uint32_t parameter =
                    GM::CouplingIndex(
                        edge,
                        static_cast<uint8_t>(ordinal),
                        Profile_.MaxDirectParentPerAxis
                    );

                local.Couplings[ordinal] =
                    std::atomic_ref<const float>(
                        weights[parameter]
                    ).load(std::memory_order_relaxed);

                local.ParentHandles[ordinal] = parent;

                valid =
                    valid &&
                    !EB::IsParentEmpty(parent) &&
                    Graph_().Before(parent.Slot, child) &&
                    std::isfinite(
                        local.Couplings[ordinal]
                    );
            }

            const HAS::ParentRowControl after =
                std::atomic_ref<const HAS::ParentRowControl>(
                    *control
                ).load(std::memory_order_acquire);

            if (before != after)
            {
                continue;
            }

            if (!valid)
            {
                return Operation::NONE;
            }

            snapshot = local;
            return Operation::FOUND;
        }

        return Operation::RETRY;
    }

}