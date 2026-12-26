// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"
#include "../../SuperNovaComputeManager/oneMath/Dense/State.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // An injective map from compact coordinates to one resident parameter,moment, or carried-state buffer. Prepared once per geometry.
    template<class Scalar>
    class BasicIndexedProjection final
    {
        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
        std::vector<size_t> Offsets_;
        size_t Extent_;
        size_t Count_{}, Start_{}, RowStride_{}, RowColumns_{};
        std::optional<sycl::queue> Queue_;
        std::shared_ptr<size_t> DeviceOffsets_;

        template<bool Scatter>
        void Transfer(Memory& memory, const Tensor& physical, const Tensor& compact) const;

    public:
        BasicIndexedProjection(size_t start, size_t rows, size_t columns, size_t stride, size_t extent);
        BasicIndexedProjection(Memory& memory, std::vector<size_t> offsets, size_t extent, ComputerDetail::DenseMathBackend backend);

        bool IsContiguous() const noexcept { return RowStride_ && (
            Count_ == RowColumns_ || RowStride_  == RowColumns_
        );}
        bool IsRectangular() const noexcept {return RowStride_ != 0;}
        // The caller keeps the physical allocation alive for the borrowed view.
        Tensor BorrowRectangle(const Tensor& physical, size_t rows, size_t columns) const;
        size_t Count() const noexcept { return Count_; }
        size_t Coordinate(size_t index) const noexcept
        {
            return IsRectangular() ? Start_ + (index / RowColumns_) * RowStride_ + index % RowColumns_ :
                                     Offsets_[index];
        }
        void Gather(Memory& memory, const Tensor& physical, const Tensor& compact) const;
        void Scatter(Memory& memory, const Tensor& physical, const Tensor& compact) const;
    };

    template<class Scalar>
    template<bool Scatter>
    void BasicIndexedProjection<Scalar>::Transfer(Memory &memory, const Tensor &physical, const Tensor &compact) const
    {
        const Tensor full = physical.Flat();
        const Tensor packed = compact.Flat();
        Require(static_cast<size_t>(full.Columns()) == Extent_ && static_cast<size_t>(packed.Columns()) == Count_ &&
            full.Device() == packed.Device(), "Dense projection geometry or residency differs");
        ComputerDetail::RequireDisJoint(full, packed);

        if (IsRectangular()) 
        {
            const size_t rows = compact.Rows();
            const size_t columns = compact.Columns();
            const size_t stride = IsContiguous() ? columns : RowStride_;
            Require(IsContiguous() || columns == RowColumns_, "Dense projection witdth differs.");
            const size_t start = Start_;
            if constexpr (Scatter) 
            {
                const Tensor range =  BorrowRectangle(physical, rows, columns);
                memory.Copy(range, compact);
            }
            else 
            {
                const Tensor range = Memory::Borrow((full.Data() + start), rows, columns, stride, 
                    (full.ExtentOfTensor() - start), full.Device());
                memory.Copy(compact, range);
            }
            return;
        }

        Scalar* dest = Scatter ? full.WriteData() : packed.WriteData();
        const Scalar* source = Scatter ? packed.Data() : full.Data();
        const bool gpu = ComputerDetail::OneMathInfo::IsGPU(full.Device());
        const size_t* offset = gpu ? DeviceOffsets_.get() :Offsets_.data();
        const auto Assign___ = [=](size_t index)
        {
            if constexpr (Scatter) dest[offset[index]] = source[index];
            else dest[index] = source[offset[index]];
        };

        if (gpu) 
        {
            sycl::queue& queue = memory.ComputeQueue();
            Require(Queue_ && *Queue_ == queue && offset && 
                sycl::get_pointer_type(source, queue.get_context()) == sycl::usm::alloc::device &&
                sycl::get_pointer_type(dest, queue.get_context()) == sycl::usm::alloc::device &&
                sycl::get_pointer_device(source, queue.get_context()) == queue.get_device() &&
                sycl::get_pointer_device(dest, queue.get_context()) == queue.get_device(),
                "Dense projection requires device buffers from its compute comtext.");
            ComputerDetail::Executor::Submit(queue, 0, Count_, Assign___);
        }
        else if (!ComputerDetail::Executor::CPU(0, Count_, Assign___)) 
        {
            throw std::runtime_error("Dense host projection failed.");
        }
    }
    using IndexedProjection = BasicIndexedProjection<float>;
}
