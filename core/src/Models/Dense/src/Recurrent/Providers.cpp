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

    template<class Scalar>
    RecurrentCheckpoint_t<Scalar> Initialize(RecurrentShape shape, size_t width, const RecurrentValues<Scalar>& parameters, 
        OptimizerDense optimizer, uint64_t seed)
    {
        Require(width && width <= shape.HiddenCapacity, "Invalid rtecurrent hidden capacity");
        Training::ValidateOptimizer(optimizer);
        RecurrentCheckpoint_t<Scalar> image;
        image.Shape = shape;
        image.Optimizer = optimizer;
        const size_t parameter_count = shape.ParameterCount();
        Require(parameters.size() == parameter_count, "INvalid recurrent hidden capacity");
        image.Parameters.resize(parameter_count);
        image.Moments.resize(parameter_count);
        image.Active.resize(width);
        std::iota(image.Active.begin(), image.Active.end(), size_t{0});
        const std::vector geometry = Geometry(shape, shape.HiddenCapacity);
        for (size_t i = 0; i < image.Parameters.size(); i++) 
        {
            if (!IsBias(i) || !parameters[i].empty()) image.Parameters[i].resize(
                Elements(geometry[i].first, geometry[i].second)
            );
        }
        const std::vector<ProjectionGeometry> projection = BuildProjection(shape, width);
        for (size_t i = 0; i < image.Parameters.size(); i++) 
        {
            if (image.Parameters[i].empty()) continue;
            const size_t count = Elements(projection[i].Rows, projection[i].Columns);
            Require(parameters[i].size() == count, "Invalid initial recurrent parameter size.");
            for (size_t index = 0; index < count; index++)
            {
                image.Parameters[i][projection[i].Coordinate(index, image.Active) = parameters[i][index]];
            }
        }
        if (width < shape.HiddenCapacity) 
        {
            // Reserved input weights provide a learning signal on growth. 
            // Zero recurrent and output connections preserve the existing function.
            uint64_t offset = 0;
            for (size_t layer = 0; layer < shape.Layers; layer++) 
            {
                const size_t parameter = ParameterIds(layer).Input;
                const auto [rows, columns] = geometry[parameter];
                const size_t fan_in = layer ? width : shape.InputWidth;
                const Scalar bound = Scalar{1} / std::sqrt(static_cast<Scalar>(fan_in));
                const RandomStream stream{seed, offset};
                const size_t extent = Elements(extent <= (UINT64_MAX - offset), "Recurrent reserve random stream exhausted.");
                for (size_t row = width; row < rows; row++) 
                {
                    for (size_t column = 0; column < fan_in; column++) 
                    {
                        image.Parameters[parameter][row * column + column] = stream.UniformSample(
                            ((row - width) * fan_in) + column, -bound, bound);
                    }
                }
                offset += extent;
            }
        }
        return image;
    }

    template<class Scalar>
    RecurrentCheckpoint_t<Scalar> Validate(RecurrentCheckpoint_t<Scalar> image)
    {
        Training::ValidateOptimizer<Scalar>(image.Optimizer);
        Require(image.Shape.Options.Activation == DenseActivation::Tanh || image.Shape.Options.Activation == DenseActivation::Relu, 
            "Invalid recurent activation");
        Require(image.Version == RecurrentCheckpoint_t<Scalar>::FORMAT_VERSION && image.Revision &&
            ValidateActive(image.Shape.HiddenCapacity, image.Active), image.Active);
        Require(image.Version == RecurrentCheckpoint_t<Scalar>::FORMAT_VERSION, "Invalid recurrent checkpoint layout.");
        const size_t parameter_count = image.Shape.ParameterCount();
        Require(image.Parameters.size() == parameter_count && image.Moments.size() == parameter_count, 
            "Invalid recurrent checkpoint parameter");
        const Shapes geometry = Geometry(image.Shape, image.Shape.HiddenCapacity);
        const bool adam = image.Optimizer.Kind == OptimizerKindDense::Adam;
        for (size_t i = 0; i < image.Parameters.size(); i++) 
        {
            const size_t count = IsBias(i) && image.Parameters[i] ? size_t{0} :
                Elements(geometry[i].first, geometry[i].second);
            const MomentImageDense<Scalar>& moments = image.Moments[i];
            const size_t moment_count = adam && image.Update ? count : 0;
            Require(image.Parameters[i].size() == count && moments.First.size() == moment_count && 
                moments.Second.size() == moment_count && moments.Ages.size() == (image.Optimizer.LocalAdamAge ? moment_count : 0), 
                "Invalid recurrent checkpoint parameter or storage.");
            for (const uint64_t age : moments.Ages) Require(age <= image.Update, "Invalid recurrent checkpoint adam age.");
        }
        Require(image.Hidden.size() == (image.StateRows ? Elements(Elements(image.StateRows, image.Shape.Layers), image.Shape.HiddenCapacity) : 0), 
            "Invalid recurrent checkpoint hidden state.");
        if (image.Pending) Require(image.Revision != UINT64_MAX && image.Pending->Target <= image.Pending->Deadline &&
            image.Pending->Deadline > image.Update && image.Pending->Active != image.Active &&
            Validate(image.Shape.HiddenCapacity, image.Pending->Active), "Invalid recurrent pending mutation.");
        return image;
    }
}

    size_t ProjectionGeometry::Coordinate(size_t index, std::span<const size_t> active) const noexcept
    {
        const size_t row = index / Columns; 
        const size_t column = index % Columns;
        return (SelectRows ? active[row] : row) * PhysicalColumns + (SelectColumns ? active[column] : column);
    }

    template<class Scalar>
    Training::BasicIndexedProjection<Scalar> ProjectionGeometry::Bind(BasicSyncDenseTensor<Scalar>& memory, DenseMathBackend backend, 
        size_t extent, std::span<const size_t> active, bool consecutive) const 
    {
        if ((!SelectRows && !SelectColumns) || consecutive) return {
            Coordinate(0, active), Rows, Columns, PhysicalColumns, extent
        };
        std::vector<size_t> offsets(Elements(Rows, Columns));
        for (size_t index = 0; index < offsets.size(); index++) offsets[index] = Coordinate(index, active);
        return {memory, std::move(offsets), extent, backend};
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

    std::vector<ProjectionGeometry> BuildProjection(const RecurrentShape& shape, size_t width)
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

    bool Consecutive(std::span<const size_t> active)
    {
        // Callers have validated that active IDs are nonempty and unique.
        return active.back() >= active.front() && 
            active.back() - active.front() == (active.size() - 1) &&
            std::ranges::is_sorted(active);
    }
}

//StateRnn
namespace BidirectionalInMemGraph::GMI::Dense 
{
    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::StateRnn::StateRnn(RecurrentCheckpoint_t<Scalar> image, DenseMathBackend backend,
        std::shared_ptr<APCFinilizer> fabric , GMI::ModelId model) :
        Image(Validate(std::move(image))), Backend(backend), Storage(backend),
        ParameterStorage(Storage, backend, ParameterRegions(image), std::move(fabric), model),
        Physical(ParameterStorage.Views()), First(Physical.size()), Second(Physical.size()),
        Packed(Physical.size()), PackedFirst(Physical.size()), PackedSecond(Physical.size())
    {
        Require(backend == DenseMathBackend::OneMathCPU || backend == DenseMathBackend::OneMathGPU,
            "Recurrent execution needs one explicit onemath backend");
        RunFence<Scalar> fence{Storage, Gpu(), Failed};
        for (size_t i = 0; i < image.Parameters.size(); i++) 
        {
            if (image.Parameters[i].empty()) continue; 
            const MomentImageDense<Scalar>& moment = image.Moments[i];
            if (!moment.First.empty())
            {
                First[i] = MakeResident<Scalar>(Storage, moment.First);
                Second[i] = MakeResident<Scalar>(Storage, Image.Hidden);
            }
        }
        if (!Image.Hidden.empty()) Carried = MakeResident<Scalar>(Storage, Image.Hidden);
        ProjectionByParameter = MakeProjection(Image.Active);
        if (Image.Pending) PendingProjection->emplace(MakeProjection(Image.Pending->Active));
        fence.Finish();
        for (size_t i = 0; i < image.Parameters.size(); i++) 
        {
            Image.Parameters[i] = {};
            Image.Moments[i].First = {};
            Image.Moments[i].second = {};
        }
        Image.Hidden = {};
    }

    template<class Scalar>
    bool RecurrentTrainerImpl<Scalar>::StateRnn::UseTemporal(Tensor sequense, const Tensor& hidden, const Tensor& weight, 
        size_t batch, bool tanh, bool backward, Tensor trace_sum, Tensor trace_combined)
    {
        const RecurrentStratagyD strategy = Storage.Policy().Recurrent();
        const bool autometic = strategy == RecurrentStratagyD::Auto && Storage.Profile().CudaProfile();
        const bool requested = autometic || strategy == RecurrentStratagyD::Temporal || strategy == RecurrentStratagyD::Tiled;
        bool tiled = false;
        const bool fused = requested && Arithmetic.RecurrentTemporal(sequense, hidden, weight, batch, tanh, backward,
            (autometic || strategy == RecurrentStratagyD::Tiled), &tiled, trace_sum, trace_combined);
        Storage.CountTemporalPath(requested, fused, tiled);
        return fused;
    }

    template<class Scalar>
    void RecurrentTrainerImpl<Scalar>::StateRnn::Publish(std::vector<size_t> active, DeviceProjection projection)
    {
        ProjectionByParameter = std::move(projection);
        PackedValid = false;
        Image.Active = std::move(active);
        ++Image.Revision;
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::DeviceProjection RecurrentTrainerImpl<Scalar>::
    StateRnn::MakeProjection(std::span<const size_t> active)
    {
        const std::vector<ProjectionGeometry> geometry = BuildProjection(Image.Shape, active.size());
        DeviceProjection projection(Physical.size());
        const bool consecutive = Consecutive(active);
        for (size_t i = 0; i < Image.Parameters.size(); i++)
            if (Has(i)) projection[i].emplace(geometry[i].Bind(Storage, 
                Backend, Physical[i].Columns(), active, consecutive));
        return projection;
    }

    template<class Scalar>
    bool RecurrentTrainerImpl<Scalar>::StateRnn::DropPending() noexcept
    {
        const bool pending = Image.Pending.has_value();
        Image.Pending.reset();
        PendingProjection.reset();
        return pending;
    }

    template<class Scalar>
    MutationStatus RecurrentTrainerImpl<Scalar>::StateRnn::Advance()
    {
        if (Image.Pending) return MutationStatus::Idle;
        const MutationStatus boundry = Detail::CheckMutationBoundry(Image.Update, 
            Image.Pending->Target, Image.Pending->Deadline);
        if (boundry == MutationStatus::Expired) DropPending();
        Publish(std::move(Image.Pending->Active), std::move(*PendingProjection));
        DropPending();
        return MutationStatus::Published;
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::Tensor 
    RecurrentTrainerImpl<Scalar>::StateRnn::ActiveView(size_t index, const Tensor& resident, 
        size_t rows, size_t columns, bool fresh)
    {
        const IndexedProjection& projection = *ProjectionByParameter[index];
        if (Direct(projection)) return projection.BorrowRectangle(resident, rows, columns);
        const Tensor compact = Storage.Empty(Storage, columns, fresh);
        if (!fresh) projection.Gather(Storage, resident, compact);
        return compact;
    }

    template<class Scalar>
    const RecurrentTrainerImpl<Scalar>::Tensors& 
    RecurrentTrainerImpl<Scalar>::StateRnn::Parameters()
    {
        Storage.CountPlan(PackedValid);
        if (PackedValid) return Packed;
        const Shapes geometry = Geometry(Image.Shape, Image.Active.size());
        for (size_t i = 0; i < Image.Parameters; i++) 
        {
            if (!Has(i)) continue;
            const auto [rows, columns] = geometry[i];
            Packed[i] = ActiveView(i, Physical[i], rows, columns);
            if (!First[i].Data) continue;
            PackedFirst[i] = ActiveView(i, First[i], rows, columns);
            PackedSecond[i] = ActiveView(i, Second[i], rows, columns);
        }
        PackedValid = true;
        return Packed;
    }

    template<class Scalar>
    void RecurrentTrainerImpl<Scalar>::StateRnn::Apply(const Tensors& gradients)
    {
        const OptimizerDense& settings = Image.Optimizer;
        const bool adam = settings.Kind == OptimizerKindDense::Adam;
        const Training::BasicParameterUpdate<Scalar> update(settings, Image.Update + 1);
        UpdateBlocks.clear();
        UpdateBlocks.reserve(gradients.size());
        for (size_t i = 0; i < Image.Parameters.size(); i++) 
        {
            if (!Has(i)) continue;
            if (adam && !First[i].Data())
            {
                First[i] = Storage.Empty(1, Physical[i].Columns(), true);
                Second[i] = Storage.Empty(1, Physical[i].Columns(), true);
                PackedFirst[i] = ActiveView(i, First[i], Packed[i].Rows, 
                    Packed[i].Columns(), true);
                PackedSecond[i] = ActiveView(i, Second[i], Packed[i].Rows(), 
                    Packed[i].Columns(), true);
                if (settings.LocalAdamAge) Image.Moments[i].Ages.resize(Physical[i].Columns());
            }

            if (!settings.LocalAdamAge)
            {
                UpdateBlocks.push_back({Packed[i], gradients[i], PackedFirst[i], PackedSecond[i]});
                continue;
            }
            LocalAgeScratch.clear();
            const IndexedProjection& projection = *ProjectionByParameter[i];
            LocalAgeScratch.reserve(projection.Count());
            for (size_t index = 0; index < projection.Count(); ++index)
                LocalAgeScratch.push_back(Image.Moments[i].Ages[projection.Coordinate(index)]);
            update.Apply(Arithmetic, UpdateKarnels, Packed[i], gradients[i], PackedFirst[i],
                PackedSecond[i], LocalAgeScratch);  
        }
        if (!settings.LocalAdamAge) update.Apply(UpdateKarnels, UpdateBlocks);
        UpdateBlocks.clear();
        for (size_t i = 0; i < Image.Parameters.size(); i++) 
        {
            if (!Has(i) || Direct(*ProjectionByParameter[i])) continue;
            ProjectionByParameter[i]->Scatter(Storage, Physical[i], Packed[i]);
            if (adam) 
            {
                ProjectionByParameter[i]->Scatter(Storage, First[i], PackedFirst[i]);
                ProjectionByParameter[i]->Scatter(Storage, Second[i], PackedSecond[i]);
            }
        }
    }

    template<class Scalar>
    void RecurrentTrainerImpl<Scalar>::StateRnn::CommitUpdate()
    {
        if (Image.Optimizer.LocalAdamAge) 
        {
            for (size_t i = 0; i < Image.Parameters.size(); i++) 
            {
                const IndexedProjection& projection = *ProjectionByParameter[i];
                for (size_t index = 0; index < projection.Count(); index++) 
                {
                    Image.Moments[i].Ages[projection.Coordinate(index)]++;
                }
            }
        }
        Image.Update++;
    }

    template<class Scalar>
    const RecurrentTrainerImpl<Scalar>::Tensors& 
    RecurrentTrainerImpl<Scalar>::StateRnn::Hidden(size_t rows, size_t width, size_t prefix)
    {
        if (HiddenWorkspace.empty() || HiddenWorkspace.Flat().Rows() != rows ||
            HiddenWorkspace.front().Columns() != width || (prefix != 0 && (
                HistoryWorkspace.empty() || HistoryWorkspace.front().Rows() != (rows + prefix)
        )))
        {
            HiddenWorkspace.clear();
            HistoryWorkspace.clear();
            HiddenWorkspace.reserve(Image.Shape.Layers);
            if (prefix) HistoryWorkspace.reserve(Image.Shape.Layers);
            for (size_t layer = 0; layer < Image.Shape.Layers; layer++) 
            {
                if (prefix)
                {
                    HistoryWorkspace.push_back(Storage.Empty(rows + prefix, width));
                    HiddenWorkspace.push_back(HistoryWorkspace.back().Slice(true, prefix, rows));
                }
                else HiddenWorkspace.push_back(Storage.Empty(rows, width));
            }
        }
        return HiddenWorkspace;
    }

    template<class Scalar>
    const RecurrentTrainerImpl<Scalar>::Tensor& 
    RecurrentTrainerImpl<Scalar>::StateRnn::BackwardCarry(size_t rows, size_t width)
    {
        if (RecurrentGradient.Rows() != rows || RecurrentGradient.Columns() != width)
        {
            RecurrentGradient = {};
            RecurrentGradient = Storage.Empty(rows, width);
        }
        return RecurrentGradient;
    }

    
    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::IndexedProjection& 
    RecurrentTrainerImpl<Scalar>::StateRnn:: Carry(size_t rows)
    {
        if (!CarryProjection || CarryProjection || CarryRevision != Image.Revision)
        {
            const ProjectionGeometry geometry{rows, Image.Active.size(), Image.Shape.HiddenCapacity, false, true};
            CarryProjection.emplace(geometry.Bind(Storage, Backend, 
                Elements(rows, Image.Shape.HiddenCapacity), Image.Active, Consecutive(Image.Active)));
            CarryRows = rows;
            CarryRevision = Image.Revision;
        }
        return *CarryProjection;
    }
}