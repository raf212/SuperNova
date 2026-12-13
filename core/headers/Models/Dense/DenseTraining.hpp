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

    struct DenseBatch final
    {
        std::span<const float> Inputs;
        // MSE uses dense target rows. Cross-entropy uses one exactly represented
        // integer class index per row, validated before admission.
        std::span<const float> Targets;
        size_t Rows{}, InputWidth{}, OutputWidth{};
    };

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
        std::vector<TensorValueF32> Gradients;
        std::vector<float> InputGradient;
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

    class DenseTrainer final
    {
        struct StateFnn;
        std::unique_ptr<StateFnn> State_;
    public:
        template<class T>
        DenseTrainer(std::unique_ptr<APCFinilizer> fabric, uint32_t instance, DenseMutationConfig config,
            ProgramDense program, OptimizerDense optimizer, DenseMathBackend backend, const TrainingCheckpointDense_t<T> restore = nullptr);
        ~DenseTrainer();

        template<class T>
        RunResultDense_t<T> Run(const DenseBatch& batch, DenseRunMode mode, bool prediction = true, bool loss = true);
        std::vector<TensorValueF32> ReadParameters();
        void WarmUp(const DenseBatch& batch);

        template<class T>
        TrainingCheckpointDense_t<T> Capture();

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
    };
}