// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DenseTraining.hpp"

namespace BidirectionalInMemGraph::GMI::Dense
{
    using ComputerDetail::DenseActivation;

    enum class RecurrentPapameter : uint8_t
    {
        InputWeight = 0,
        RecurrentWeight = 1,
        HiddenBias = 2,
        OutputWeight = 3,
        OutputBias = 4,
        RecurrentBias = 5,
        Count = 6
    };

    template<class T>
    using RecurrentValues = std::vector<std::vector<T>>;

    static constexpr std::optional<DenseActivation> RecurrentActivation(DenseActivation da) noexcept
    {
        return da == DenseActivation::Identity ? std::nullopt : std::optional(da);
    }

    struct RecurrentOptions final
    {
        DenseActivation Activation{DenseActivation::Tanh};
        bool CrossEntropy{};
        bool FinalStepLoss{};
        bool operator==(const RecurrentOptions&) const = default;
    };

    struct RecurrentShape final
    {
        size_t InputWidth{}, HiddenCapacity{}, OutputWidth{};
        RecurrentOptions Options{};
        size_t Layers{1};
        size_t ParameterCount() const;
        bool operator == (const RecurrentShape&) const = default;
    };

    template<class T>
    struct RecurrentCheckpoint_t final
    {
        struct PendingEdit final
        {
            std::vector<size_t> Active;
            uint64_t Target{}, Deadline{};
        };

        static constexpr uint32_t FORMAT_VERSION = 4;
        uint32_t Version{FORMAT_VERSION};
        RecurrentShape Shape;
        OptimizerDense Optimizer;
        uint64_t Revision{1}, Update{};
        std::vector<size_t> Active;
        RecurrentValues<T> Parameters;
        std::vector<MomentImageDense<T>> Moments;
        std::optional<PendingEdit> Pending;
        size_t StateRows{};
        std::vector<T> Hidden;
    };

    template<class T>
    struct RecurrentResult_t final
    {
        uint64_t Revision{}, Update{};
        std::optional<T> Loss;
        std::vector<T> Predictions, FinalHidden, InputGradient, InitialHiddenGradient;
        RecurrentValues<T> Gradients;
    };

    template<class T>
    struct RecurrentBatch_t
    {
        std::span<const T> Inputs;
        std::span<const T> Targets;
        size_t Steps{}, Rows{};
        // Time-major inputs and targets. FinalStepLoss uses one batch of targets.
        // CrossEntropy uses one class index per prediction row included in the loss.
        // An explicit initial hidden state uses layer, batch, then active slot order.
        std::span<const T> InitialHidden;
        bool CarryState{};
    };

    // Stacked vanilla recurrent layers with an affine readout per time step.
    // Layers share an active slot list. The layer and parameter family remain
    // part of each physical coordinate, including both axes of each W_hh.
    struct RecurrentActiveState final
    {
        uint64_t Revision{}, Update{};
        std::vector<size_t> Active;
        // Indexed by parameter family; an absent bias has no APC
        std::vector<std::optional<std::pair<uint32_t, uint32_t>>> Regions;
    };

    struct RecurrentFabricPlan final
    {
        struct APC final
        {
            uint32_t Slot;
            uint32_t CellCapacity;
            size_t ParameterIndex;
            SchemaDefinition::RegionSchemaTable Schema;
        };
        GMI::BuildModelDescriptionIndivisually Model;
        std::vector<APC> APCs;
    };

    namespace Training { template<class> class BasicIndexedProjection; }

    template<class Scalar>
    class RecurrentTrainerImpl final
    {
        struct StateRnn;
        std::unique_ptr<StateRnn> State_;

        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
        using Math = ComputerDetail::BasicArithmetiOfDT<Scalar>;
        using IndexedProjection = Training::BasicIndexedProjection<Scalar>;
        using DeviceProjection = std::vector<std::optional<IndexedProjection>>;
        using Tensors = std::vector<Tensor>;
    public:
        static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);
        RecurrentTrainerImpl(RecurrentShape shape, size_t hidden_width, const RecurrentValues<Scalar>& parameters,
            OptimizerDense optimizer, uint64_t reserved_seed = 0);

        RecurrentTrainerImpl(RecurrentShape shape, size_t hidden_width, const RecurrentValues<Scalar>& parameters,
            OptimizerDense optimizer, uint64_t reserved_seed, DenseMathBackend backend);

        explicit RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint);
        
        RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend);
        // Slots are supplied in checkpoint parameter order, omitting absent biases.
        static RecurrentFabricPlan PlanFabric(const RecurrentCheckpoint_t<Scalar>& checkpoint,
            GMI::ModelId model, std::span<const uint32_t> slots);

        // Install the plan, open its APCs and load the physical parameter image before binding.
        // The checkpoint supplies the active order and optimizer state.
        RecurrentTrainerImpl(std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model,
            const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend);
        ~RecurrentTrainerImpl();

        RecurrentResult_t<Scalar> Run(const RecurrentBatch_t<Scalar>& batch, DenseRunMode mode, bool return_outputs = true,
            bool last_prediction_only = false, bool return_loss = true, bool recurrent_hidden = true);

        RecurrentCheckpoint_t<Scalar> Capture() const;

        size_t ActiveWidth() const;
        RecurrentActiveState ActiveState() const;
        void ResetStates(bool enabled);
        DenseExecutionStats Stats() const;
        RecurrentShape Shape() const noexcept;
        void ResetHidden();
        MutationStatus Advance();
        MutationStatus Prepare(uint64_t expected_revision, std::vector<size_t> active,
            uint64_t target_update, uint64_t deadline_update);
        bool Cancel();
        MutationStatus SetActive(uint64_t expected_revision, std::vector<size_t> active);

        template<ComputerDetail::TrainingInput T>
        RecurrentResult_t<Scalar> Run(const RecurrentBatch_t<T>& batch, DenseRunMode mode, bool return_outputs = true,
            bool last_prediction_only = false, bool return_loss = true, bool return_hidden = true)
        {
            const std::vector<Scalar> inputs = ConvertTrainingValues<Scalar>(batch.Inputs);
            const std::vector<Scalar> targets = ConvertTrainingValues<Scalar>(batch.Targets, 
                Shape().Options.CrossEntropy);
            const std::vector<Scalar> initial = ConvertTrainingValues<Scalar>(batch.InitialHidden);
            return Run(RecurrentBatch_t<Scalar>{inputs, targets, batch.Steps, batch.Rows, initial, batch.CarryState},
                mode, return_outputs, last_prediction_only, return_loss, return_hidden);
        }
    };

}