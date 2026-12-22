// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../Execution.hpp"
#include "../../../../SuperNovaComputeManager/oneMath/Dense/Policy.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    void Require(bool condition, const char* message)
    {
        if (!condition) throw std::invalid_argument(message);
    }

    size_t Elements(size_t rows, size_t columns)
    {
        Require(rows && columns && rows <= std::numeric_limits<int64_t>::max() / columns &&
                rows <= SIZE_MAX / sizeof(float) / columns,
                "Invalid Dense matrix size.");
        return rows * columns;
    }

    void Download(Memory& memory, const Tensor& tensor, std::vector<float>& output)
    {
        output.resize(Elements(tensor.Rows(), tensor.Columns()));
        memory.Download(tensor, output);
    }

    void CheckGradient(const TensorDescription& parameter, const Tensor& gradient)
    {
        const bool bias = parameter.Shape.size() == 1;
        Require(gradient.Data() && gradient.Rows() == (bias ? 1u : parameter.Shape[0]) && 
            gradient.Columns() == (bias ? parameter.Shape[0] : parameter.Shape[1]), 
            "AOT gradient differs from current parameter geometry.");
    }

    Layout::Layout(const DensePass& pass, const Memory& memory) :
        Revision(pass.model.StructureRevision), Tiles(pass.model.DenseIR.Tensors.size()),
        Extents(pass.Segments.size()), Bindings(Tiles.size()), Updates(Tiles.size()), 
        Coverage(Tiles.size()), FitsPackingBudget(Tiles.size()), GroupPacks(memory.Policy().GroupPacks(memory.Profile()))
    {
        size_t budget = ComputerDetail::PolicyThresholdsD::PackedBytesLimit;
        using RegionKey = std::pair<uint32_t, MacroColumnOfAPC>;
        std::vector<std::pair<RegionKey, size_t>> regions;
        std::vector<std::pair<std::uintptr_t, size_t>> addresses;
        regions.reserve(pass.Regions.size());
        addresses.reserve(pass.Regions.size());
        for (size_t i = 0; i < pass.Regions.size(); i++) 
        {
            const DenseResidentRegion& region = pass.Regions[i];
            regions.emplace_back(RegionKey{region.APC.Slot, region.Region}, i);
            addresses.emplace_back(reinterpret_cast<std::uintptr_t>(region.Data), region.Bytes);
        }
        std::ranges::sort(regions);
        std::ranges::sort(addresses);
        for (size_t i  = 0; i < pass.Segments.size(); i++) 
        {
            const DenseSegment& tile = pass.Segments[i];
            const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(tile.Data);
            auto owner = std::ranges::upper_bound(addresses, address, {}, &decltype(addresses)::value_type::first);
            Require(owner != addresses.begin(), "Dense tile has no region");
            --owner;
            const uint64_t offset = address - owner->first;
            Require(offset < owner->second && offset % sizeof(float) == 0, "Dense tile exceeds its region.");
            Extents[i] = (owner->second - offset) / sizeof(float);
            Tiles.at(tile.Tensor).push_back(i);
        }
        for (size_t i = 0; i < Bindings.size(); i++) 
        {
            const TensorDescription& tensor = pass.model.DenseIR.Tensors[i];
            std::vector<Binding>& dest = Bindings[i];
            dest.reserve(tensor.Bindings.size());
            auto owner = regions.end();
            for (const TensorBindings& binding : tensor.Bindings) 
            {
                const ModelAPC& apc = pass.model.Assignments.at(tensor.LayerIndex).at(binding.APCIndex);
                const RegionKey key{apc.Slot, binding.Column};
                if (owner == regions.end() || owner->first != key) 
                {
                    owner = std::ranges::lower_bound(regions, key, {}, &decltype(regions)::value_type::first);
                }
                Require(owner != regions.end() && owner->first == key, "Dense binding has no region");
                const size_t region = owner->second;
                Require(apc.Generation == pass.Regions[region].APC.Generation &&
                    uint64_t{binding.APCOffset} + binding.ElementCount <= (pass.Regions[region].Bytes / sizeof(float)), 
                    "Dense binding exceeds its generation checked region");
                if (!dest.empty()) 
                {
                    Binding& previous = dest.back();
                    if (previous.Region == region && (previous.PhysicalOffset + previous.Count) == binding.APCOffset && 
                        previous.LogicalOffset + previous.Count == binding.TensorOffset) 
                    {
                        previous.Count += binding.ElementCount;
                        continue;
                    }
                }
                dest.push_back({region, binding.APCOffset, 
                    static_cast<size_t>(binding.TensorOffset), binding.ElementCount});
            }

            if (tensor.Shape.size() == 2 && !Tiles[i].empty()) 
            {
                const DenseSegment& first = pass.Segments[Tiles[i].front()];
                const bool complete = Tiles[i].size() == 1 && first.FirstRow == 0 && first.FirstColumn == 0 &&
                    first.Rows == tensor.Shape[0] && first.Columns == tensor.Shape[1];
                const size_t bytes = Elements(tensor.Shape[0], tensor.Shape[1] * sizeof(float));
                if (!complete && bytes <= budget) FitsPackingBudget[i] = true; budget -= bytes;
                Coverage[i].FullRows = Coverage[i].FullColumns = true;
                for (const size_t idx : Tiles[i]) 
                {
                    const DenseSegment& tile = pass.Segments[idx];
                    Coverage[i].FullRows &= tile.FirstRow == 0 && tile.Rows == tensor.Shape[0];
                    Coverage[i].FullColumns &= tile.FirstColumn == 0 && tile.Columns == tensor.Shape[1];
                }
                // Consecutive logical rows in one APC often leave dormant columns between physical rows.
                // Group only an equal-width arithmetic run.
                for (const Binding& binding : dest) 
                {
                    auto& plan = Updates[i];
                    if (!plan.empty()) 
                    {
                        UpdateGroup& group = plan.back();
                        if (group.Region == binding.Region && group.Columns == binding.Count &&
                            group.LogicalOffset + group.Rows * group.Columns == binding.LogicalOffset && 
                            binding.PhysicalOffset > group.PhysicalOffset
                        )
                        {
                            const size_t distance = binding.PhysicalOffset - group.PhysicalOffset;
                            if (group.Rows == 1 && distance >= group.Columns) group.PhysicalStride = distance;
                            if ((distance / group.Rows) == group.PhysicalStride && (distance % group.Rows) == 0) 
                            {
                                group.Rows++; continue;
                            }
                        }
                    }
                    plan.push_back({binding.Region, binding.PhysicalOffset, binding.LogicalOffset,
                        1, binding.Count, binding.Count});
                }
            }
        }
    }

}