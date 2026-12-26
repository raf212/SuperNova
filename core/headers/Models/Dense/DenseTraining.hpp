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

    template<ComputerDetail::TrainingInput Input>
    class BasicDenseTrainer final
    {
        struct StateFnn;
        std::unique_ptr<StateFnn> State_;
    public:
        using Scalar = ComputerDetail::TrainingScalar<Input>;
        BasicDenseTrainer(std::shared_ptr<APCFinilizer> fabric, uint32_t instance, DenseMutationConfig config,
            ProgramDense program, OptimizerDense optimizer, DenseMathBackend backend,
            const TrainingCheckpointDense_t<Scalar>* restore = nullptr);
        ~BasicDenseTrainer();

        RunResultDense_t<Scalar> Run(const DenseBatch_t<Input>& batch, DenseRunMode mode, bool prediction = true, bool loss = true);
        std::vector<ComputerDetail::TensorValue<Scalar>> ReadParameters();
        void WarmUp(const DenseBatch_t<Input>& batch);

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
    };
    using DenseTrainer = BasicDenseTrainer<float>;
}