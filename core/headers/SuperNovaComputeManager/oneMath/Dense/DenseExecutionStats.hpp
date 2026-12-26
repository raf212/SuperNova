// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace BidirectionalInMemGraph::ComputerDetail 
{
    struct DenseExecutionPolicy;

    //Responsibility: Record the numerical operations executed by the dense computational subsystem.
    //How much numerical execution work did SuperNova request?
    struct DenseArithmeticStats final
    {
        uint64_t GemmCalls{};
        uint64_t ReductionCalls{};
        uint64_t ElementwiseCalls{};
        uint64_t OptimizerGroups{};
    };

    //Responsibility: Account for data movement and numerical representation preparation.
    //How much data movement and preparation did the computation require?
    struct DenseTransferStats final
    {
        uint64_t UploadCalls{};
        uint64_t UploadBytes{};

        uint64_t DownloadCalls{};
        uint64_t DownloadBytes{};

        uint64_t DeviceCopyBytes{};
        uint64_t HostCopyBytes{};

        uint64_t ProjectionBytes{};
        uint64_t GemmPackBytes{};
        uint64_t PackedCopyGroups{};
    };

    //Responsibility: Record storage management, scratch-memory reuse and tensor ownership verification.
    //How efficiently is SuperNova managing its numerical memory?
    struct DenseStorageStats final
    {
        // Arena operations
        uint64_t ArenaAllocations{};
        uint64_t ArenaReuses{};
        uint64_t ArenaProbes{};

        // Memory gauges
        uint64_t ArenaBytes{};
        uint64_t PeakArenaBytes{};

        // Tensor ownership and validation
        uint64_t PointerChecks{};
        uint64_t OwnedViewHits{};
    };

    //Responsibility: Record computational strategy selection, execution-plan reuse and specialized execution paths.
    struct DenseDispatchStats final
    {
        // Execution plan management
        uint64_t PlanHits{};
        uint64_t PlanBuilds{};

        // Dense GEMM execution strategies
        uint64_t SingleGemmPaths{};
        uint64_t DirectGemmPaths{};
        uint64_t PackedGemmPaths{};
        uint64_t DirectGemmTiles{};

        // Recurrent temporal execution
        uint64_t TemporalKernels{};
        uint64_t TemporalQueueLayers{};
        uint64_t TemporalFallbackLayers{};
        uint64_t TemporalTiledLayers{};
    };

    //Responsibility: Account for asynchronous completion tracking and explicit synchronization.
    //How much synchronization and completion-management overhead is SuperNova introducing?
    struct DenseCompletionStats final
    {
        uint64_t CompletionWaits{};
        uint64_t CompletionMarkers{};
        uint64_t ReusedCompletionEvents{};
    };


    struct DenseExecutionStats
    {
        DenseArithmeticStats Arithmetic{};
        DenseTransferStats Transfer{};
        DenseStorageStats Storage{};
        DenseDispatchStats Dispatch{};
        DenseCompletionStats Completion{};
    };

    enum class DenseGemmPath : uint8_t
    {
        Single = 0,
        Direct = 1,
        Packed = 2
    };

    enum class Opcode : uint8_t
    {
        Input = 0,
        Target,
        Parameter,
        Transpose,
        Matmul,
        Addmm,
        ReLu,
        ReLuBackward,
        SumRows,
        MSE,
        MSEBackward,
        One,
        Tanh,
        TanhBackward,
        CrossEntropy,
        CrossEntropyBackward
    };

    enum class OptimizerKindDense : uint8_t
    {
        SGD = 0,
        Adam = 1
    };

    enum class DenseRunMode
    {
        Predict = 0,
        Evalute = 1,
        Gradients = 2,
        Train = 3
    };

    enum class ExecutionSchedules : uint8_t
    {
        Pred = 0,
        PredAndLoss = 1,
        TrainWithParamGrad = 2,
        TrainWithParamAndInputGrad = 3,
        TrainWithoutLossReporting = 4,
        Count = 5
    };

    enum class OpArity : uint8_t
    {
        Nullary = 0,
        Unary = 1,
        Binary = 2,
        Ternary = 3
    };
    
}