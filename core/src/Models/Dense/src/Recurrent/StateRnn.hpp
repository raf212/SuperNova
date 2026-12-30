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
    bool Consecutive(std::span<const size_t> active);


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
        Tensors HiddenWorkspace;
        Tensors HistoryWorkspace;
        Tensors GradientWorkspace;
        Tensors RecurrentGradient;
        std::vector<uint64_t> LocalAgeScratch;
        std::vector<typename BasicParameterUpdateKernels<Scalar>::Block> UpdateBlocks;
        bool Failed{};

        StateRnn(RecurrentCheckpoint_t<Scalar> image, DenseMathBackend backend,
            std::shared_ptr<APCFinilizer> fabric = {}, GMI::ModelId model = GMI::NO_MODEL);

        void Publish(std::vector<size_t> active, DeviceProjection projection);
        bool Gpu() const noexcept {return OneMathInfo::IsGPU(Backend);}
        bool Has(size_t index) const noexcept {return Physical[index].Data() != nullptr;}
        bool UseTemporal(Tensor sequense, const Tensor& hidden, const Tensor& weight, size_t batch, bool tanh, bool backward,
            Tensor trace_sum = {}, Tensor trace_combined = {});
        DeviceProjection MakeProjection(std::span<const size_t> active);
        bool DropPending() noexcept;
        MutationStatus Advance();
        Tensor ActiveView(size_t index, const Tensor& resident, size_t rows, size_t columns, bool fresh = false);
        const Tensors& Parameters();
        void Apply(const Tensors& gradients);
        void CommitUpdate();
        const Tensors& Hidden(size_t rows, size_t width, size_t prefix);
        const Tensor& BackwardCarry(size_t rows, size_t width);
        IndexedProjection& Carry(size_t rows);
        

        bool RequireHealthy() const 
        {
            if (Failed || !ParameterStorage.Healthy()) throw std::runtime_error(
                "Recurrent execution failed. Restore preceding checkpoint.");
        }
        bool Ready() const noexcept {return Image.Pending && Detail::CheckMutationBoundry(
            Image.Update, Image.Pending->Target, Image.Pending->Deadline) == MutationStatus::Prepared;}
        bool Direct(const IndexedProjection& projection) const noexcept
        {
            return projection.IsContiguous() || (!Image.Optimizer.LocalAdamAge && projection.IsRectangular());
        }
    };
}