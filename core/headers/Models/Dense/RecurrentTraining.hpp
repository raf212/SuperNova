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
        bool FirstStepLoss{};
        bool operator == (const RecurrentOptions&) const
        {
            return RecurrentActivation(Activation).has_value();
        }
    };

    struct RecurrentShape final 
    {
        size_t InputWidth, HiddenCapacity{}, OutputWidth{};
        RecurrentOptions Options{};
        size_t Layers{};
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

        static constexpr uint32_t FORMAT_VERSION = 1;
        uint32_t Version{FORMAT_VERSION};
        RecurrentShape Shape;
        uint64_t Revision{}, Update{};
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

    class RecurrentTrainer final 
    {
        struct StateRnn;
        std::unique_ptr<StateRnn> State_;

    public:
        template<class T>
        RecurrentTrainer(RecurrentShape shape, size_t hidden_width, const RecurrentValues<T>& parameters, 
            OptimizerDense optimizer, uint64_t reserved_seed = 0);
        
        template<class T>
        RecurrentTrainer(RecurrentShape shape, size_t hidden_width, const RecurrentValues<T>& parameters, 
            OptimizerDense optimizer, uint64_t reserved_seed, DenseMathBackend backend);

        template<class T>
        explicit RecurrentTrainer(const RecurrentCheckpoint_t<T>& checkpoint);
        template<class T>
        RecurrentTrainer(const RecurrentCheckpoint_t<T>& checkpoint, DenseMathBackend backend);
        ~RecurrentTrainer();
        
        template<class T>
        RecurrentResult_t<T> Run(const RecurrentBatch_t<T>& batch, DenseRunMode mode, bool retuen_outputs = true,
            bool last_prediction_only = false, bool return_loss = true);

        template<class T>
        RecurrentCheckpoint_t<T> Capture() const;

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
    };

}