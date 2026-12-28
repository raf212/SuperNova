// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "StateRnn.hpp"

namespace BidirectionalInMemGraph::GMI::Dense 
{
namespace {
    using Training::Elements;
    using Training::Require;
    using namespace ComputerDetail;
    using MatrixShape = std::pair<size_t, size_t>;
    using Shapes = std::vector<MatrixShape>;

    constexpr size_t FIRST_LP = static_cast<size_t>(RecurrentPapameter::Count);
    constexpr size_t EXTRA_LP = 4;

    constexpr size_t Index(RecurrentPapameter id) {return static_cast<size_t>(id);}
    constexpr size_t WY = Index(RecurrentPapameter::OutputWeight);
    constexpr size_t BY = Index(RecurrentPapameter::OutputBias);

    struct LayerParameters final
    {
        size_t Input, Recurrent, InputBias, RecurrentBias;
    };

    LayerParameters ParameterIds(size_t layer)
    {
        if (!layer) return {Index(RecurrentPapameter::InputWeight), Index(RecurrentPapameter::RecurrentWeight),
            Index(RecurrentPapameter::HiddenBias), Index(RecurrentPapameter::RecurrentBias)};
        const size_t start = FIRST_LP + (layer - 1) * EXTRA_LP;
        return {start, (start + 1), (start + 1), (start + 3)};
    }

    bool IsBias(size_t index)
    {
        if (index < FIRST_LP) return index == BY || index == Index(RecurrentPapameter::HiddenBias) ||
            Index(RecurrentPapameter::RecurrentBias);
        return (index - FIRST_LP) % EXTRA_LP >= 2;
    }

    Shapes Geometry(const RecurrentShape& shape, size_t hidden)
    {
        Shapes result(shape.ParameterCount());
        result[WY] = {shape.OutputWidth, hidden};
        result[BY] = {1, shape.OutputWidth};
        for (size_t layer = 0; layer < shape.Layers; layer++) 
        {
            const LayerParameters ids = ParameterIds(layer);
            result[ids.Input] = {hidden, layer == 0 ? shape.InputWidth : hidden};
            result[ids.Recurrent] = {hidden, hidden};
            result[ids.InputBias] = {1, hidden};
            result[ids.RecurrentBias] = {1, hidden};
        }
        return result;
    }

    bool ValidateActive(size_t capacity, std::span<const size_t> active)
    {
        if (active.empty() || active.size() > capacity) return false;
        std::vector<bool> seen(capacity);
        for (const size_t slot : active) 
        {
            if (slot >= capacity || seen[slot]) return false;
            seen[slot] = true;
        }
        return true;
    }

    bool Consecutive(std::span<const size_t> active)
    {
        // Callers have validated that active IDs are nonempty and unique.
        return active.back() >= active.front() && 
            active.back() - active.front() == (active.size() - 1) &&
            std::ranges::is_sorted(active);
    }

    struct ProjectionGeometry final 
    {
        size_t Rows{}, Columns{}, PhysicalColumns{};
        bool SelectRows{}, SelectColumns{};

        size_t Coordinate(size_t index, std::span<const size_t> active) const noexcept
        {
            const size_t row = index / Columns; 
            const size_t column = index % Columns;
            return (SelectRows ? active[row] : row) * PhysicalColumns + (SelectColumns ? active[column] : column);
        }

        template<class Scalar>
        Training::BasicIndexedProjection<Scalar> Bind(BasicSyncDenseTensor<Scalar>& memory, DenseMathBackend backend, 
            size_t extent, std::span<const size_t> active, bool consecutive) const 
        {
            if ((!SelectRows && !SelectColumns) || consecutive) return {
                Coordinate(0, active), Rows, Columns, PhysicalColumns, extent
            };
            std::vector<size_t> offsets(Elements(Rows, Columns));
            for (size_t index = 0; index < offsets.size(); index++) offsets[index] = Coordinate(index, active);
            return {memory, std::move(offsets), extent, backend};
        }
    };

    constexpr std::vector<ProjectionGeometry> BuildProjection(const RecurrentShape& shape, size_t width)
    {
        const Shapes full = Geometry(shape, shape.HiddenCapacity);
        const Shapes compact = Geometry(shape, width);
        std::vector<ProjectionGeometry> result(full.size());
        const auto Project___ = [&](size_t parameter, bool select_rows, bool select_columns)
        {
            const auto [rows, columns] = compact[parameter];
            result[parameter] = {rows, columns, full[parameter].second, select_rows, select_columns};
        };
        Project___(WY, false, true);
        Project___(BY, false, false);
        for (size_t layer = 0; layer < shape.Layers; layer++) 
        {
            const LayerParameters ids = ParameterIds(layer);
            Project___(ids.Input, true, layer != 0);
            Project___(ids.Recurrent, true, true);
            Project___(ids.InputBias, false, true);
            Project___(ids.RecurrentBias, false, true);
        }
        return result;
    }
}

    template<class Scalar>
    std::vector<Training::BasicRecurrentParameterRegion<Scalar>> ParameterRegions(const RecurrentCheckpoint_t<Scalar>& image)
    {
        const Shapes geometry = Geometry(image.Shape, image.Shape.HiddenCapacity);
        std::vector<Training::BasicRecurrentParameterRegion<Scalar>> regions(geometry.size());
        const auto Describe___ = [&](size_t id, std::string name, size_t layer)
        {
            const auto [rows, columns] = geometry[id];
            regions[id] = {std::move(name), layer, rows, columns, image.Parameters[id]};
        };
        for (size_t layer = 0; layer < image.Shape; layer++) 
        {
            const LayerParameters ids = ParameterIds(layer);
            const std::string suffix = "_l" + std::to_string(layer);
            describe(ids.Input, "rnn.weight_ih" + suffix, layer);
            describe(ids.Recurrent, "rnn.weight_hh" + suffix, layer);
            describe(ids.InputBias, "rnn.bias_ih" + suffix, layer);
            describe(ids.RecurrentBias, "rnn.bias_hh" + suffix, layer);
        }
        describe(WY, "readout.weight", image.Shape.Layers);
        describe(BY, "readout.bias", image.Shape.Layers);
        return regions;
    }
}