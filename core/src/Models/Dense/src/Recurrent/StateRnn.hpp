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

    struct ProjectionGeometry
    {
        size_t Rows{}, Columns{}, PhysicalColumns{};
        bool SelectRows{}, SelectColumns{};
        size_t Coordinate(size_t index, std::span<const size_t> active) const noexcept;
        template<class Scalar>
        Training::BasicIndexedProjection<Scalar> Bind(BasicSyncDenseTensor<Scalar>& memory, DenseMathBackend backend, 
            size_t extent, std::span<const size_t> active, bool consecutive) const;
    };

    template<class Scalar>
    std::vector<Training::BasicRecurrentParameterRegion<Scalar>> ParameterRegions(const RecurrentCheckpoint_t<Scalar>& image);

    template<class Scalar>
    struct RunFence final 
    {
        BasicSyncDenseTensor<Scalar>& Storage;
        bool GPU;
        bool& Failed;
        bool Finished{};
        ~RunFence()
        {
            if (Finished) return;
            Failed = true;
            if (GPU) try {Storage.ComputeQueue().wait();} catch (...) {}
        }
        void Finish()
        {
            Storage.Wait(); Finished = true;
        }
    };
    template<class Scalar>
    BasicSyncDenseTensor<Scalar> MakeResident(BasicSyncDenseTensor<Scalar>& memory, std::span<const Scalar> values)
    {
        const BasicDenseTensor<Scalar> resident = memory.Empty(1, values.size());
        memory.Copy(resident, memory.Upload(values, 1, values.size()));
        return resident;
    }
    std::vector<ProjectionGeometry> BuildProjection(const RecurrentShape& shape, size_t width);


    template<class Scalar>
    struct RecurrentTrainerImpl<Scalar>::StateRnn
    {
        RecurrentCheckpoint_t<Scalar> Image;
        DenseMathBackend Backend;
        Memory Storage;
        Math Arithmetic{Storage};
        BasicParameterUpdateKernels<Scalar> UpdateKarnels{Storage};
        mutable std::mutex Mutex;
        Training::BasicRecurrentStorage<Scalar> ParameterStorage;
        const Tensors& Physical;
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

        bool Gpu() const noexcept {return OneMathInfo::IsGPU(Backend);}
        bool Has(size_t index) const noexcept {return Physical[index].Data() != nullptr;}
        bool RequireHealthy() const 
        {
            if (Failed || !ParameterStorage.Healthy()) throw std::runtime_error(
                "Recurrent execution failed. Restore preceding checkpoint.");
        }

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

        DeviceProjection MakeProjection(std::span<const size_t> active)
        {
            const std::vector<ProjectionGeometry> geometry = BuildProjection(Image.Shape, active.size());
        }

        explicit StateRnn(RecurrentCheckpoint_t<Scalar> image, DenseMathBackend backend,
            std::shared_ptr<APCFinilizer> fabric = {}, GMI::ModelId model = GMI::NO_MODEL) :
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



    };
}