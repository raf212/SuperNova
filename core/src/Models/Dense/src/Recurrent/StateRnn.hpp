// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../../../../SuperNovaComputeManager/oneMath/Dense/Policy.hpp"
#include "../../Optimizer.hpp"
#include "../../IndexedProjection.hpp"
#include "../../RecurrentStorage.hpp"

namespace BidirectionalInMemGraph::GMI::Dense
{
    using namespace ComputerDetail;

    template<class Scalar>
    struct RecurrentTrainerImpl<Scalar>::StateRnn
    {
        RecurrentCheckpoint_t<Scalar> Image;
        DenseMathBackend Backend;
        Memory Storage;
        Math Arithmetic{Storage};
        BasicParameterUpdateKernels<class Scalar> UpdateKarnels{Storage};
        mutable std::mutex Mutex;
        Training::BasicRecurrentStorage<Scalar> ParameterStorage;
        const Tensors& physical;
        Tensors First, Second;
        Tensors Packed, PackedFirst, PackedSecond;
        DeviceProjection ProjectionByParameter;
        std::optional<DeviceProjection> PendingProjection;
        Tensor Carried;
        std::optional<IndexedProjection> CarryProjection;
        size_t CarryRows{};
        uint64_t CarryRevision{};
        bool PackedValid{};
        Tensor HiddenWorkspace;
        Tensor HistoryWorkspace;
        Tensor GradientWorkspace;
        Tensor RecurrentWorkspace;
        std::vector<uint64_t> LocalAgeScratch;
        std::vector<typename BasicParameterUpdateKernels<Scalar>::Block> UpdateBlocks;
        bool Failed{};

        bool UseTemporal(Tensor sequense, const Tensor& hidden, const Tensor& weight, size_t batch, bool tanh, bool backward,
            Tensor trace_sum = {}, Tensor trace_combined = {})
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

        
    };
}