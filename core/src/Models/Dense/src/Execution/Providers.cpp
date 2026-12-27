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
                rows <= SIZE_MAX / sizeof(double) / columns,
                "Invalid Dense matrix size.");
        return rows * columns;
    }

    template<class Scalar>
    void Download(ComputerDetail::BasicSyncDenseTensor<Scalar>& memory, const ComputerDetail::BasicDenseTensor<Scalar>& tensor, std::vector<Scalar>& output)
    {
        output.resize(Elements(tensor.Rows(), tensor.Columns()));
        memory.Download(tensor, output);
    }

    template<class Scalar>
    void CheckGradient(const TensorDescription& parameter, const ComputerDetail::BasicDenseTensor<Scalar>& gradient)
    {
        Require(parameter.Shape.size() == 1 || parameter.Shape.size() == 2, "Invalid gradient rank");
        const bool bias = parameter.Shape.size() == 1;
        Require(gradient.Data() && gradient.Rows() == (bias ? 1u : parameter.Shape[0]) &&
            gradient.Columns() == (bias ? parameter.Shape[0] : parameter.Shape[1]),
            "AOT gradient differs from current parameter geometry.");
    }

    template<class Scalar>
    BasicLayout<Scalar>::BasicLayout(const DensePass& pass, const ComputerDetail::BasicSyncDenseTensor<Scalar>& memory) :
        Revision(pass.Model.StructureRevision), Tiles(pass.Model.DenseIR.Tensors.size()),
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
            constexpr auto dtype = std::is_same_v<Scalar, double> ? SD::DataTypeOfMacroColumn::FLOAT64_T : SD::DataTypeOfMacroColumn::FLOAT32_T;
            Require(region.Data && region.Bytes && region.Bytes % sizeof(Scalar) == 0 &&
                region.DType == dtype, "Dense region differs from tensor precision");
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
            Require(offset < owner->second && address % alignof(Scalar) == 0 && offset % sizeof(Scalar) == 0, "Dense tile exceeds its region.");
            Extents[i] = (owner->second - offset) / sizeof(Scalar);
            Require(tile.Rows && tile.Columns && tile.LeadingDimension >= tile.Columns &&
                uint64_t{tile.Rows - 1} * tile.LeadingDimension + tile.Columns <= Extents[i],
                "Dense tile exceeds the owner extent");
            Tiles.at(tile.Tensor).push_back(i);
        }
        for (size_t i = 0; i < Bindings.size(); i++)
        {
            const TensorDescription& tensor = pass.Model.DenseIR.Tensors[i];
            std::vector<Binding>& dest = Bindings[i];
            dest.reserve(tensor.Bindings.size());
            auto owner = regions.end();
            for (const TensorBindings& binding : tensor.Bindings)
            {
                const ModelAPC& apc = pass.Model.Assignments.at(tensor.LayerIndex).at(binding.APCIndex);
                const RegionKey key{apc.Slot, binding.Column};
                if (owner == regions.end() || owner->first != key)
                {
                    owner = std::ranges::lower_bound(regions, key, {}, &decltype(regions)::value_type::first);
                }
                Require(owner != regions.end() && owner->first == key, "Dense binding has no region");
                const size_t region = owner->second;
                Require(apc.Generation == pass.Regions[region].APC.Generation &&
                    uint64_t{binding.APCOffset} + binding.ElementCount <= (pass.Regions[region].Bytes / sizeof(Scalar)),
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
                const size_t count = Elements(tensor.Shape[0], tensor.Shape[1]);
                Require(count <= SIZE_MAX / sizeof(Scalar), "Dense parameter exceeds address space");
                const size_t bytes = count * sizeof(Scalar);
                if (!complete && bytes <= budget)
                {
                    FitsPackingBudget[i] = true;
                    budget -= bytes;
                }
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


namespace {
    using Op = Opcode;
    using ComputerDetail::DenseActivation;
    template<class Scalar>
    using Value = typename BasicExecution<Scalar>::Value;

    template<class Scalar>
    ComputerDetail::BasicDenseTensor<Scalar> BorrowTile(const DenseSegment& tile, size_t extent, ComputerDetail::DenseMathBackend device)
    {
        return ComputerDetail::BasicSyncDenseTensor<Scalar>::Borrow(static_cast<const Scalar*>(tile.Data), tile.Rows,
            tile.Columns, tile.LeadingDimension, extent, device);
    }

    template<class Scalar>
    const ComputerDetail::BasicDenseTensor<Scalar>& Material(const Value<Scalar>& val)
    {
        Require(val.View.Data() != nullptr, "Expected a Dense intermediate tensor.");
        return val.View;
    }

    template<class Scalar>
    ComputerDetail::BasicDenseTensor<Scalar> Multiply(const Value<Scalar>& left, const Value<Scalar>& right, const DensePass& pass, const BasicLayout<Scalar>& layout,
        ComputerDetail::BasicSyncDenseTensor<Scalar>& memory, ComputerDetail::BasicArithmetiOfDT<Scalar>& math, std::vector<ComputerDetail::BasicDenseTensor<Scalar>>& packed_weights)
    {
        using ComputerDetail::DenseGemmPath;

        if (left.View.Data() && right.View.Data())
        {
            Require(left.View.Columns() == right.View.Rows(), "Dense GEMM dimensions differ");
            ComputerDetail::BasicDenseTensor<Scalar> out = memory.Empty(left.View.Rows(), right.View.Columns());
            math.Gemm(out, left.View, right.View, false);
            return out;
        }

        const bool tiled_left = left.Parameter != NO_TENSOR;
        const Value<Scalar>& weight = tiled_left ? left : right;
        const ComputerDetail::BasicDenseTensor<Scalar>& dense = Material<Scalar>(tiled_left ? right : left);
        const std::vector<uint32_t>& dims = pass.Model.DenseIR.Tensors.at(weight.Parameter).Shape;
        Require(dims.size() == 2, "Dense GEMM requires a rank-two APC weight.");
        const uint32_t rows = dims[weight.Transposed ? 1 : 0];
        const uint32_t columns = dims[weight.Transposed ? 0 : 1];
        Require(tiled_left ? columns == dense.Rows() : rows == dense.Columns(),
            "APC weight and dense GEMM dimensions differ");
        const typename BasicLayout<Scalar>::TileIndexes& tiles = layout.Tiles[weight.Parameter];
        if (tiles.size() == 1)
        {
            const size_t index = tiles.front();
            const DenseSegment& tile = pass.Segments[index];
            ComputerDetail::BasicDenseTensor<Scalar> operand = BorrowTile<Scalar>(tile, layout.Extents[index], dense.Device());
            if (weight.Transposed) operand = operand.Transpose();
            if (tile.FirstRow == 0 && tile.FirstColumn == 0 &&
                operand.Rows() == rows && operand.Columns() == columns)
            {
                const ComputerDetail::BasicDenseTensor<Scalar> out = memory.Empty(tiled_left ? rows : dense.Rows(),
                    tiled_left ? dense.Columns() : columns);
                memory.CountGemmPath(ComputerDetail::DenseGemmPath::Single, 1);
                if (tiled_left) math.Gemm(out, operand, dense, false);
                else math.Gemm(out, dense, operand, false);
                return out;
            }
        }
        // A patchwork of small fragments costs a BLAS submission per tile.
        // Pack these weights once per pass so forward and backward see the same admitted weights. Small projections still borrow APC tiles.
        const size_t batch = tiled_left ? dense.Columns() : dense.Rows();
        const bool pack = layout.FitsPackingBudget[weight.Parameter] && memory.Policy().Pack(
            rows, columns, batch, memory.Profile(), tiles.size());
        const typename BasicLayout<Scalar>::TileCoverage coverage = layout.Coverage[weight.Parameter];
        const bool beta = !(tiled_left != weight.Transposed ? coverage.FullColumns : coverage.FullRows);
        ComputerDetail::BasicDenseTensor<Scalar> out = memory.Empty(tiled_left ? rows : dense.Rows(),
            tiled_left ? dense.Columns() : columns, !pack && beta);
        memory.CountGemmPath(pack ? DenseGemmPath::Packed : DenseGemmPath::Direct, tiles.size());
        if (pack)
        {
            ComputerDetail::BasicDenseTensor<Scalar>& packed = packed_weights[weight.Parameter];
            if (!packed.Data())
            {
                packed = ReadParameter(pass, layout, weight.Parameter, memory);
                memory.CountProjection(Elements(packed.Rows(), packed.Columns()) * sizeof(Scalar));
            }
            const ComputerDetail::BasicDenseTensor<Scalar> operand = weight.Transposed ? packed.Transpose() : packed;
            if (tiled_left) math.Gemm(out, operand, dense, false);
            else math.Gemm(out, dense, operand, false);
            return out;
        }

        for (const size_t idx : tiles)
        {
            const DenseSegment& tile = pass.Segments[idx];
            const uint32_t first_row = weight.Transposed ? tile.FirstColumn : tile.FirstRow;
            const uint32_t first_column = weight.Transposed ? tile.FirstRow : tile.FirstColumn;
            ComputerDetail::BasicDenseTensor<Scalar> value = BorrowTile<Scalar>(tile, layout.Extents[idx], dense.Device());
            if (weight.Transposed) value = value.Transpose();
            if (tiled_left) math.Gemm(out.Slice(true, first_row, value.Rows()), value,
                dense.Slice(true, first_column, value.Columns()), beta);
            else math.Gemm(out.Slice(false, first_column, value.Columns()),
                dense.Slice(false, first_row, value.Rows()), value, beta);
        }
        return out;
    }

    template<class Scalar>
    void AddBias(ComputerDetail::BasicDenseTensor<Scalar> out, const Value<Scalar>& bias, const DensePass& pass, const BasicLayout<Scalar>& layout,
        ComputerDetail::BasicSyncDenseTensor<Scalar>& memory, ComputerDetail::BasicArithmetiOfDT<Scalar>& math, std::vector<ComputerDetail::BasicDenseTensor<Scalar>>& packed_weights, DenseActivation activation)
    {
        Require(bias.Parameter != NO_TENSOR && !bias.Transposed, "Expected an APC bias");
        const auto& shape = pass.Model.DenseIR.Tensors[bias.Parameter].Shape;
        Require(shape.size() == 1 && shape[0] == out.Columns(), "Dense bias dimension differ");
        if (layout.GroupPacks && layout.Tiles[bias.Parameter].size() > 1)
        {
            ComputerDetail::BasicDenseTensor<Scalar>& packed = packed_weights[bias.Parameter];
            if (!packed.Data()) { packed = ReadParameter(pass, layout, bias.Parameter, memory); memory.CountProjection(Elements(packed.Rows(), packed.Columns()) * sizeof(Scalar)); }
            math.AddBias(out, packed.Transpose(), activation);
            return;
        }
        for (const uint32_t idx : layout.Tiles[bias.Parameter])
        {
            const DenseSegment& tile = pass.Segments[idx];
            math.AddBias(out.Slice(false, tile.FirstRow, tile.Rows),
                BorrowTile<Scalar>(tile, layout.Extents[idx], out.Device()).Transpose(), activation);
        }
    }

    size_t Arity(Op op)
    {
        switch (op)
        {
            case Op::Input: case Op::Target: case Op::Parameter: case Op::One: return 0;
            case Op::Transpose: case Op::ReLu: case Op::Tanh: case Op::SumRows: return 1;
            case Op::Matmul: case Op::ReLuBackward: case Op::TanhBackward:
            case Op::MSE: case Op::CrossEntropy: return 2;
            case Op::Addmm: case Op::MSEBackward: case Op::CrossEntropyBackward: return 3;
        }
        throw std::invalid_argument("Unknown Dense opcode.");
    }

}

    template struct BasicLayout<float>;
    template struct BasicLayout<double>;
    template void Download(Memory&, const Tensor&, std::vector<float>&);
    template void Download(ComputerDetail::BasicSyncDenseTensor<double>&,
        const ComputerDetail::BasicDenseTensor<double>&, std::vector<double>&);
    template void CheckGradient(const TensorDescription&, const Tensor&);
    template void CheckGradient(const TensorDescription&, const ComputerDetail::BasicDenseTensor<double>&);
}
