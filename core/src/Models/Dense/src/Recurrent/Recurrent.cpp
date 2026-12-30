// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "Providers.cpp"

namespace BidirectionalInMemGraph::GMI::Dense
{
    size_t RecurrentShape::ParameterCount() const
    {
        Require(Layers && Layers - 1 <= (SIZE_MAX - FIRST_LP) / EXTRA_LP, "Invalid recurrent layer count.");
        return FIRST_LP + (Layers -1) * EXTRA_LP;
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(RecurrentShape shape, size_t width, const RecurrentValues<Scalar>& parameters,
                                       OptimizerDense optimizer, uint64_t seed)
        : RecurrentTrainerImpl(shape, width, parameters, optimizer, seed, DenseMathBackend::OneMathCPU)
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(RecurrentShape shape, size_t width, const RecurrentValues<Scalar>& parameters,
                                       OptimizerDense optimizer, uint64_t seed, DenseMathBackend backend)
        : State_(std::make_unique<StateRnn>(Initialize(shape, width, parameters, optimizer, seed), backend))
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint)
        : RecurrentTrainerImpl(checkpoint, DenseMathBackend::OneMathCPU)
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend)
        : State_(std::make_unique<StateRnn>(checkpoint, backend))
    {}

    template<class Scalar>
    RecurrentFabricPlan RecurrentTrainerImpl<Scalar>::PlanFabric(const RecurrentCheckpoint_t<Scalar>& checkpoint,
        GMI::ModelId model, std::span<const uint32_t> slots)
    {
        const auto image = Validate(checkpoint);
        return Training::BasicRecurrentStorage<Scalar>::Plan(ParameterRegions(image), model, slots);
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model,
        const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend)
    {
        Require(fabric && GMI::IsModelIdValid(model), "An installed recurrent Fabric model is required.");
        State_ = std::make_unique<StateRnn>(checkpoint, backend, std::move(fabric), model);
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::~RecurrentTrainerImpl() = default;

    template<class Scalar>
    size_t RecurrentTrainerImpl<Scalar>::ActiveWidth() const
    {
        std::lock_guard lock(State_->Mutex);
        return State_->Image.Active.size();
    }

    template<class Scalar>
    RecurrentActiveState RecurrentTrainerImpl<Scalar>::ActiveState() const
    {
        std::lock_guard lock(State_->Mutex);
        State_->RequireHealthy();
        const RecurrentCheckpoint_t<Scalar>& image = State_->Image;
        return {image.Revision, image.Update, image.Active, State_->ParameterStorage.Regions()};
    }

    template<class Scalar>
    RecurrentResult_t<Scalar> RecurrentTrainerImpl<Scalar>::Run(const RecurrentBatch_t<Scalar>& batch, 
        DenseRunMode mode, bool return_outputs, bool last_prediction_only, bool return_loss, bool recurrent_hidden)
    {
        StateRnn& state = *State_;
        std::lock_guard lock(state.Mutex);
        RecurrentCheckpoint_t<Scalar>& image = state.Image;
        Memory& memory = state.Storage;
        Math& math = state.Arithmetic;
        state.RequireHealthy();
        const bool predict = mode == DenseRunMode::Predict;
        const bool train = mode == DenseRunMode::Train;
        const bool gradients = mode == DenseRunMode::Gradients;
        Require(predict || train || gradients || mode == DenseRunMode::Evalute, "Invalid recurrent rune mode.");
        const size_t rows = Elements(batch.Steps, batch.Rows);
        const size_t width = train && state.Ready() ? image.Pending->Active.size() : image.Active.size();
        const RecurrentShape& shape = image.Shape;
        const bool classification = shape.Options.CrossEntropy;
        const bool final_only = shape.Options.FinalStepLoss;
        const size_t target_rows = final_only ? batch.Rows : rows;
        const size_t target_width = classification ? 1 : shape.OutputWidth;
        Require(batch.Inputs.size() == Elements(rows, shape.InputWidth) &&
                (predict || batch.Targets.size() == Elements(target_rows, target_width)) &&
                (batch.InitialHidden.empty() || batch.InitialHidden.size() == Elements(Elements(batch.Rows, shape.Layers), width)) &&
                (!batch.CarryState || !batch.InitialHidden.empty() || !image.StateRows || image.StateRows == batch.Rows),
                "Invalid recurrent batch geometry or carried state.");
        if (!predict && classification)
        {
            Require(shape.OutputWidth <= (uint64_t{1} << std::numeric_limits<Scalar>::digits), 
                "Class count exceeds exect training scalar, index capacity.");
            for (const Scalar label : batch.Targets) 
            {
                Require(label >= 0.0f && label < static_cast<Scalar>(shape.OutputWidth) && 
                    std::trunc(label) == label, "Recurrent class index is out of range or non-integral");
            }
        }
        Require(!train || image.Update != UINT64_MAX, "Recurrent update counter exausted.");
        RecurrentResult_t<Scalar> result;
        RunFence<Scalar> fench{memory, state.Gpu(), state.Failed};
        if (train) (void) state.Advance();
        const Tensors& w = state.Parameters();
        const Tensor input = memory.Upload(batch.InitialHidden, rows, shape.InputWidth);
        const size_t state_rows = Elements(batch.Rows, shape.Layers);
        Tensor initial;
        if (!batch.InitialHidden.empty()) initial = memory.Upload(batch.InitialHidden, state_rows, width);
        else
        {
            initial = memory.Empty(state_rows, width, !batch.CarryState || !image.StateRows);
            if (batch.CarryState && image.StateRows) 
                state.Carry(state_rows).Gather(memory, state.Carried, initial);
        }

        const auto Time___ = [&](const Tensor& tensor, size_t step)
        {
            return tensor.Slice(true, step * batch.Rows, batch.Rows);
        };
        const auto HiddenLayer___ = [&](const Tensor& tensor, size_t layer)
        {
            return tensor.Slice(true, layer * batch.Rows, batch.Rows);
        };
        // Opt-in diagnostics observe the tensors of this admitted pass, without
        // substituting a shorter sequence or forcing a different execution route.
        // getenv(depricated in windows)
        std::ofstream trace;
        if (const char* path = std::getenv("SN_RNN_TRACE_FILE"); path && *path)
        {
            trace.open(path, std::ios::app);
            Require(bool(trace), "Could not open recurrent trace file.");
            trace << std::setprecision(9);
        }
        const auto Observe___ = [&](const char* stage, size_t layer, size_t step, const Tensor& tensor)
        {
            if (!trace.is_open()) return;
            std::vector<Scalar> values;
            Training::Download(memory, tensor, values);
            memory.Wait();
            trace << image.Revision << ',' << image.Update << ',' << layer << ',' << step << ','
                  << stage << ',' << tensor.Rows() << ',' << tensor.Columns() << ','
                  << tensor.RowStride() << ',' << tensor.ColumnStride();
            for (Scalar value : values) trace << ',' << value;
            trace << '\n';
            Require(bool(trace), "Could not write recurrent trace.");
        };
        const  auto TraceWorspace___ = [&]()
        {
            return trace.is_open() && state.Gpu() ? memory.Empty(rows, width) : Tensor{};
        };
        const bool tanh_activation = shape.Options.Activation == DenseActivation::Tanh;
        const bool prefix_history = !predict && (train || gradients) &&
            batch.Rows<= static_cast<size_t>(INT64_MAX) - rows && 
            memory.Policy().UsePrefix(batch.Steps, batch.Rows, width, memory.Profile());
        const Tensors& hidden = state.Hidden(rows, width, prefix_history ? batch.Rows : 0);
        const bool emit_outputs = return_outputs || gradients || predict;
        Tensor final_hidden;
        const bool emmit_hidden = emit_outputs && (recurrent_hidden || gradients);
        const bool use_final_hidden = emmit_hidden || batch.CarryState;
        if (use_final_hidden && shape.Layers > 1) final_hidden = memory.Empty(state_rows, width);
        for (size_t layer = 0; layer < shape.Layers; layer++) 
        {
            const LayerParameters ids = ParameterIds(layer);
            const Tensor& layer_input = layer ? hidden[layer - 1] : input;
            const Tensor& sequence = hidden[layer];
            math.Gemm(sequence, layer_input, w[ids.Input].Transpose(), false, true);
            Observe___("input_projection", layer, 0, sequence);
            const bool input_bias = state.Has(ids.InputBias);
            const bool hidden_bias = state.Has(ids.RecurrentBias);
            if (input_bias && hidden_bias) math.AddBiasPair(sequence, w[ids.InputBias], w[ids.RecurrentBias]);
            Observe___("biased_input", layer, 0, sequence);
            const Tensor seed = HiddenLayer___(initial, layer);
            if (prefix_history) memory.Copy(Time___(state.HistoryWorkspace[layer], 0), seed);
            const Tensor recurrent_trace = TraceWorspace___(), preactivation_trace = TraceWorspace___();
            const bool fused = state.UseTemporal(sequence, seed, w[ids.Recurrent], batch.Rows, tanh_activation, 
                false, recurrent_trace, preactivation_trace);
            if (fused && trace.is_open())
            {
                Observe___("recurrent_projection", layer, 0, recurrent_trace);
                Observe___("preactivation", layer, 0, preactivation_trace);
            }
            if (!fused) 
            {
                Tensor previous = seed;
                typename Math::PreciseRightOperand recurrent_weight;
                const Tensor transpose_weight = w[ids.Recurrent].Transpose();
                for (size_t step = 0; step < batch.Steps; step++) 
                {
                    const Tensor current = Time___(sequence, step);
                    math.Gemm(current, previous, transpose_weight, true, true, &recurrent_weight);
                    Observe___("preactivation", layer, step, current);
                    if (tanh_activation) math.Tanh(current);
                    else math.ReluInPlace(current);
                    Observe___("hidden_step", layer, step, current);
                    previous = current;
                }
            }
            Observe___(fused ? "temporal_hidden" : "queue_hidden", layer, 0, sequence);
            if (use_final_hidden)
            {
                const Tensor final_step = Time___(sequence, batch.Steps - 1);
                if (shape.Layers == 1) final_hidden = final_step;
            }
        }

        const Tensor last_hidden = Time___(hidden.back(), batch.Steps);
        // Read out the full sequence only when it is requested or a loss needs it.
        const bool last_readout = (predict || final_only) && (last_prediction_only || !emit_outputs);
        const Tensor prediction = memory.Empty(last_readout ? batch.Rows : rows, shape.OutputWidth);
        math.Gemm(prediction, last_readout ? last_hidden : hidden.back(), w[WY].Transpose(), false, true);
        if (state.Has(BY)) math.AddBias(prediction, w[BY]);
        Observe___("logits", shape.Layers, 0, prediction);
        result.Revision = image.Revision;
        if (emit_outputs) 
        {
            const Tensor requested = last_prediction_only && !last_readout ? Time___(prediction, batch.Steps - 1) : prediction;
            Training::Download(memory, requested, result.Predictions);
            if (emmit_hidden) Training::Download(memory, final_hidden, result.FinalHidden);
        }

        Tensor carried;
        if (batch.CarryState)
        {
            carried = batch.InitialHidden.empty() && image.StateRows ? state.Carried :
                memory.Empty(1, Elements(state_rows, shape.HiddenCapacity), true);
            state.Carry(state_rows).Scatter(memory, carried, final_hidden);
        }

        if (!predict)
        {
            const Tensor logits = final_only && !last_readout ? Time___(prediction, batch.Steps - 1) : prediction;
            const Tensor target = memory.Upload(batch.Targets, target_rows, target_width);
            Tensor loss, selected_gradient;
            if (classification && return_loss && (train || gradients))
                std::tie(loss, selected_gradient) = math.CrossEntropyWithGradient(logits, target);
            else if (return_loss)
                loss = classification ? math.CrossEntropy(logits, target) : math.MSE(logits, target);
            if (loss.Data())
            {
                result.Loss.emplace();
                memory.Download(loss, {&*result.Loss, 1});
            }
            if (train || gradients)
            {
                if (!selected_gradient.Data())
                {
                    selected_gradient = classification ? math.CrossEntropyBackward(logits, target) :
                                                         math.MSEBackward(logits, target);
                }
                const Tensor readout_input = final_only ? last_hidden : hidden.back();
                Observe___("loss_gradient", shape.Layers, 0, selected_gradient);
                Tensors& grads = state.GradientWorkspace;
                struct ReleaseGradients
                {
                    Tensors& Views;
                    ~ReleaseGradients() { Views.clear(); }
                } release{grads};
                grads.resize(w.size());
                grads[WY] = memory.Empty(shape.OutputWidth, width);
                math.Gemm(grads[WY], selected_gradient.Transpose(), readout_input, false);
                if (state.Has(BY)) grads[BY] = math.SumRows(selected_gradient);

                Tensor delta = memory.Empty(rows, width, final_only);
                math.Gemm(final_only ? Time___(delta, batch.Steps - 1) : delta, selected_gradient, w[WY], false);
                Tensor recurrent_grad;
                const Tensor initial_grad = gradients ? memory.Empty(state_rows, width) : Tensor{};
                for (size_t layer = shape.Layers; layer-- > 0;)
                {
                    const LayerParameters ids = ParameterIds(layer);
                    const Tensor& sequence = hidden[layer];
                    Observe___("upstream", layer, 0, delta);
                    const Tensor carry_trace = TraceWorspace___(), combined_trace = TraceWorspace___();
                    const bool fused = state.UseTemporal(delta, sequence, w[ids.Recurrent], batch.Rows, tanh_activation, true,
                        carry_trace, combined_trace);
                    if (fused && trace.is_open())
                    {
                        Observe___("recurrent_carry", layer, 0, carry_trace);
                        Observe___("combined_gradient", layer, 0, combined_trace);
                    }
                    if (!fused)
                    {
                        if (!recurrent_grad.Data()) recurrent_grad = state.BackwardCarry(batch.Rows, width);
                        for (size_t step = batch.Steps; step-- > 0;)
                        {
                            const Tensor current = Time___(delta, step);
                            const Tensor output = Time___(sequence, step);
                            if (step + 1 != batch.Steps)
                                math.RecurrentDerivative(current, output, recurrent_grad, tanh_activation);
                            else if (tanh_activation) math.TanhBackward(current, output);
                            else math.ReluBackward(current, output);
                            Observe___("delta_step", layer, step, current);
                            if (step || gradients) math.Gemm(recurrent_grad, current, w[ids.Recurrent], false);
                            if (step || gradients) Observe___("recurrent_carry", layer, step, recurrent_grad);
                        }
                    }
                    Observe___(fused ? "temporal_delta" : "queue_delta", layer, 0, delta);
                    if (gradients)
                    {
                        const Tensor initial_layer = HiddenLayer___(initial_grad, layer);
                        if (fused) math.Gemm(initial_layer, Time___(delta, 0), w[ids.Recurrent], false);
                        else memory.Copy(initial_layer, recurrent_grad);
                    }

                    if (state.Has(ids.InputBias) || state.Has(ids.RecurrentBias))
                    {
                        const Tensor bias_gradient = math.SumRows(delta);
                        if (state.Has(ids.InputBias)) grads[ids.InputBias] = bias_gradient;
                        if (state.Has(ids.RecurrentBias)) grads[ids.RecurrentBias] = bias_gradient;
                    }
                    const Tensor& layer_input = layer ? hidden[layer - 1] : input;
                    grads[ids.Input] = memory.Empty(width, layer_input.Columns());
                    grads[ids.Recurrent] = memory.Empty(width, width);
                    math.Gemm(grads[ids.Input], delta.Transpose(), layer_input, false);
                    if (prefix_history)
                        math.Gemm(grads[ids.Recurrent], delta.Transpose(),
                                  state.HistoryWorkspace[layer].Slice(true, 0, rows), false);
                    else
                    {
                        math.Gemm(grads[ids.Recurrent], Time___(delta, 0).Transpose(), HiddenLayer___(initial, layer), false);
                        if (batch.Steps > 1)
                        {
                            const size_t count = rows - batch.Rows;
                            math.Gemm(grads[ids.Recurrent], delta.Slice(true, batch.Rows, count).Transpose(),
                                      sequence.Slice(true, 0, count), true);
                        }
                    }
                    Observe___("input_weight_gradient", layer, 0, grads[ids.Input]);
                    Observe___("recurrent_weight_gradient", layer, 0, grads[ids.Recurrent]);
                    if (layer || gradients)
                    {
                        const Tensor downstream = memory.Empty(rows, layer_input.Columns());
                        math.Gemm(downstream, delta, w[ids.Input], false);
                        delta = downstream;
                    }
                }
                if (gradients)
                {
                    result.Gradients.resize(w.size());
                    for (size_t i = 0; i < w.size(); ++i)
                        if (state.Has(i)) Training::Download(memory, grads[i], result.Gradients[i]);
                    Training::Download(memory, delta, result.InputGradient);
                    Training::Download(memory, initial_grad, result.InitialHiddenGradient);
                }
                if (train) state.Apply(grads);
            }
        }

        fench.Finish();
        state.RequireHealthy();
        if (train) state.CommitUpdate();
        if (batch.CarryState)
        {
            image.StateRows = batch.Rows;
            state.Carried = std::move(carried);
        }
        result.Update = image.Update;
        return result;
    }

    template<class Scalar>
    void RecurrentTrainerImpl<Scalar>::ResetStates(bool enabled)
    {
        const std::lock_guard lock(State_->Mutex);
        State_->Storage.ResetStats(enabled);
    }

    template<class Scalar>
    ComputerDetail::DenseExecutionStats RecurrentTrainerImpl<Scalar>::Stats() const
    {
        const std::lock_guard lock(State_->Mutex);
        return State_->Storage.Stats();
    }

    template<class Scalar>
    RecurrentCheckpoint_t<Scalar> RecurrentTrainerImpl<Scalar>::Capture() const
    {
        StateRnn& state = *State_;
        std::lock_guard lock(state.Mutex);
        state.RequireHealthy();
        RecurrentCheckpoint_t<Scalar> result = state.Image;
        RunFence<Scalar> fence{state.Storage, state.Gpu(), state.Failed};
        for (size_t i = 0; i < result.Parameters.size(); i++)
        {
            if (!state.Has(i)) continue;
            Training::Download(state.Storage, state.Physical[i], result.Parameters[i]);
            if (state.First[i].Data())
            {
                Training::Download(state.Storage, state.First[i], result.Moments[i].First);
                Training::Download(state.Storage, state.Second[i], result.Moments[i].Second);
            }
        }
        if (result.StateRows) Training::Download(state.Storage, state.Carried, result.Hidden);
        fence.Finish();
        state.RequireHealthy();
        return result;
    }

    template<class Scalar>
    RecurrentShape RecurrentTrainerImpl<Scalar>::Shape() const noexcept
    {
        return State_->Image.Shape;
    }

    template<class Scalar>
    void RecurrentTrainerImpl<Scalar>::ResetHidden()
    {
        std::lock_guard lock(State_->Mutex);
        State_->Image.StateRows = 0;
        State_->Carried = {};
        State_->CarryProjection.reset();
    }

    template<class Scalar>
    MutationStatus RecurrentTrainerImpl<Scalar>::Prepare(uint64_t expected_revision, std::vector<size_t> active,
                                             uint64_t target_update, uint64_t deadline_update)
    {
        StateRnn& state = *State_;
        std::lock_guard lock(state.Mutex);
        state.RequireHealthy();
        RecurrentCheckpoint_t<Scalar>& image = state.Image;
        if (image.Pending) return MutationStatus::Busy;
        if (expected_revision != image.Revision) return MutationStatus::Stale;
        if (active.size() > image.Shape.HiddenCapacity) return MutationStatus::Capacity;
        if (!ValidActive(image.Shape.HiddenCapacity, active) || deadline_update < target_update ||
            target_update < image.Update || (target_update - image.Update) < MIN_MUTATION_LEAD) return MutationStatus::Invalid;
        if (active == image.Active) return MutationStatus::Idle;
        try 
        {
            state.PendingProjection.emplace(state.MakeProjection(active));
        }
        catch (const std::bad_alloc&) {return MutationStatus::Capacity;}
        catch (const std::length_error&) {return MutationStatus::Capacity;}
        catch (const sycl::exception&)
        {
            state.Failed = true;
            return MutationStatus::DeviceFailure;
        }
        image.Pending.emplace(typename RecurrentCheckpoint_t<Scalar>::PendingEdit{
            std::move(active), target_update, deadline_update
        });
        return MutationStatus::Prepared;
    }

    template<class Scalar>
    MutationStatus RecurrentTrainerImpl<Scalar>::Advance()
    {
        std::lock_guard lock(State_->Mutex);
        State_->RequireHealthy();
        return State_->Advance();
    }

    template<class Scalar>
    bool RecurrentTrainerImpl<Scalar>::Cancel()
    {
        std::lock_guard lock(State_->Mutex);
        return State_->DropPending();
    }

    template<class Scalar>
    MutationStatus RecurrentTrainerImpl<Scalar>::SetActive(uint64_t expected_revision, std::vector<size_t> active)
    {
        StateRnn& state = *State_;
        std::lock_guard lock(state.Mutex);
        state.RequireHealthy();
        RecurrentCheckpoint_t<Scalar>& image = state.Image;
        if (expected_revision != image.Revision) return MutationStatus::Stale;
        if (active.size() > image.Shape.HiddenCapacity) return MutationStatus::Capacity;
        if (!ValidActive(image.Shape.HiddenCapacity, active)) return MutationStatus::Invalid;
        if (image.Pending) return MutationStatus::Busy;
        if (active == image.Active) return MutationStatus::Idle;
        if (image.Revision == UINT64_MAX) return MutationStatus::Capacity;
        try
        {
            DeviceProjection projection = state.MakeProjection(active);
            state.Publish(std::move(active), std::move(projection));
            return MutationStatus::Published;
        }
        catch (const std::bad_alloc&) { return MutationStatus::Capacity; }
        catch (const std::length_error&) { return MutationStatus::Capacity; }
        catch (const sycl::exception&)
        {
            state.Failed = true;
            return MutationStatus::DeviceFailure;
        }
    }
    template class RecurrentTrainerImpl<float>;
    template class RecurrentTrainerImpl<double>;
}