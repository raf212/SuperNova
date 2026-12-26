// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "../ModelIR/Runtime/DenseMutation.hpp"

namespace BidirectionalInMemGraph::GMI::Dense 
{
    using ComputerDetail::Opcode;
    using ComputerDetail::OptimizerKindDense;
    using ComputerDetail::DenseRunMode;
    using TensorValueF32 = ComputerDetail::TensorValue<float>;
    using ComputerDetail::DenseMathBackend;
    using ComputerDetail::DenseExecutionStats;

    struct InstructionDense final
    {
        Opcode Code{};
        // Parameter uses A as a Dense ModelIR tensor index. Other operands are value IDs.
        uint32_t A{}, B{}, C{};
        bool operator == (const InstructionDense&) const = default;
    };

    struct ProgramDense final
    {
        std::vector<InstructionDense> Instructions{};
        // Prediction, loss, parameter gradients in GradientTensors order, then optional input gradient.
        std::vector<uint32_t> Outputs;
        std::vector<uint32_t> GradientTensors;
        bool operator == (const ProgramDense&) const = default;
    };

    struct OptimizerDense
    {
        OptimizerKindDense Kind{};
        double Lr{0.01};
        double Beta1{0.9};
        double Beta2{0.999};
        double Epsilon{1e-8};
        bool LocalAdamAge{};
        bool operator == (const OptimizerDense&) const = default;
    };

    template<ComputerDetail::TrainingInput T>
    struct DenseBatch_t final
    {
        std::span<const T> Inputs;
        // MSE uses dense target rows. Cross-entropy uses one exactly represented
        // integer class index per row, validated before admission.
        std::span<const T> Targets;
        size_t Rows{}, InputWidth{}, OutputWidth{};
    };

    using DenseBatch = DenseBatch_t<float>;

    template<class T>
    struct MomentImageDense
    {
        std::vector<T> First;
        std::vector<T> Second;
        std::vector<uint64_t> Ages;
    };

    template<class T>
    struct RunResultDense_t
    {
        uint64_t Revision{}, Pass{};
        size_t Rows{}, Columns{};
        std::vector<T> Prediction;
        std::optional<T> Loss;
        std::vector<ComputerDetail::TensorValue<T>> Gradients;
        std::vector<T> InputGradient;
    };

    template<class T>
    struct TrainingCheckpointDense_t final
    {
        DenseMutationImage Fabric;
        ProgramDense Program;
        OptimizerDense Optimizer;
        uint64_t Step{};
        std::vector<MomentImageDense<T>> Moments{};
    };
    // A training pass can retain host views until its completion fence.
    // These converted buffers therefore live for the entire synchronous Run.
    template<class Scalar, ComputerDetail::TrainingInput T>
    std::vector<Scalar> ConvertTrainingValues(std::span<const T> values, bool class_indices = false)
    {
        std::vector<Scalar> converted;
        converted.reserve(values.size());
        for (const T value : values) 
        {
            const Scalar numeric = static_cast<Scalar>(value);
            if (class_indices && static_cast<long double>(numeric) != static_cast<long double>(value))
                throw std::invalid_argument{"Training class index loses precision during conversion"};
            converted.push_back(numeric);
        }
        return converted;
    }

    template<class Scalar>
    class DenseTrainerImpl final
    {
        struct StateFnn;
        std::unique_ptr<StateFnn> State_;
    public:
        static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);
        
        DenseTrainerImpl(std::shared_ptr<APCFinilizer> fabric, uint32_t instance, DenseMutationConfig config,
            ProgramDense program, OptimizerDense optimizer, DenseMathBackend backend,
            const TrainingCheckpointDense_t<Scalar>* restore = nullptr);
        ~DenseTrainerImpl();

        RunResultDense_t<Scalar> Run(const DenseBatch_t<Scalar>& batch, DenseRunMode mode, bool prediction = true, bool loss = true);
        std::vector<ComputerDetail::TensorValue<Scalar>> ReadParameters();
        void WarmUp(const DenseBatch_t<Scalar>& batch);
        TrainingCheckpointDense_t<Scalar> Capture();

        void ResetStats(bool enabled);
        DenseExecutionStats Stats() const;
        MdlSnapCPtr Model() const noexcept;
        uint64_t LastPass() const;
        uint64_t LastUpdate() const;
        size_t OutputWidth() const noexcept;
        bool UseClassTargets() const noexcept;
        MutationStatus Prepare(MutationRequest request);
        MutationStatus ADvance();
        // Publish a ready update-clock edit before the next write without advancing either clock.
        MutationStatus AdvanceUpdate();
        bool Cancel();

        template<ComputerDetail::TrainingInput T>
        RunResultDense_t<Scalar> Run(const DenseBatch_t<T>& batch, DenseRunMode mode, bool prediction = true, bool loss = true)
        {
            const std::vector inputs = ConvertTrainingValues<Scalar>(batch.Inputs);
            const std::vector targets = ConvertTrainingValues<Scalar>(batch.Targets, UseClassTargets());
            return Run(DenseBatch_t<Scalar>{inputs, targets, batch.Rows, batch.Inputs, batch.OutputWidth}, 
                mode, prediction, loss);
        }
    };
    using DenseTrainer = DenseTrainerImpl<float>;
}