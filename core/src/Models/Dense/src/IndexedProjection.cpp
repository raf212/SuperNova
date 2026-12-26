// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../IndexedProjection.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    using ComputerDetail::OneMathInfo;

    template<class Scalar>
    BasicIndexedProjection<Scalar>::BasicIndexedProjection(size_t start, size_t rows, size_t
        columns, size_t stride, size_t extent) :
        Extent_(extent), Count_(Elements(rows, columns)), 
        Start_(start), RowStride_(stride), RowColumns_(columns)
    {
        Require(stride >= columns && start < extent && columns <= (extent - start) &&
            (rows - 1) <= (extent - start - columns) / stride, "Dense rectangle exceeds its physical extent");
    }

    template<class Scalar>
    BasicIndexedProjection<Scalar>::BasicIndexedProjection(Memory& memory, std::vector<size_t> offsets,
        size_t extent, ComputerDetail::DenseMathBackend backend) :
        Offsets_(std::move(offsets)), Extent_(extent), Count_(Offsets_.size())
    {
        Require(Count_ != 0 && Count_ <= Extent_, "Invalid dense projection size");
        for (const size_t offset : Offsets_) Require(offset < Extent_, 
            "Dense projection offset exceeds its physical extent");
        std::vector<size_t> stored = Offsets_;
        std::ranges::sort(stored);
        Require(std::ranges::adjacent_find(stored) == stored.end(), 
            "Dense projection aliases physical coordinates");
        if (!OneMathInfo::IsGPU(backend)) return;

        Queue_ = memory.ComputeQueue();
        size_t* pointer = sycl::malloc_device<size_t>(Offsets_.size(), *Queue_);
        if (!pointer) throw std::bad_alloc{};
        DeviceOffsets_ = std::shared_ptr<size_t>(pointer, [queue = *Queue_](size_t* allocation) mutable{
            queue.wait();
            sycl::free(allocation, queue);
        });
        Queue_->memcpy(pointer, Offsets_.data(), (Offsets_.size() * sizeof(size_t))).wait_and_throw();
    }

    template<class Scalar>
    ComputerDetail::BasicDenseTensor<Scalar> BasicIndexedProjection<Scalar>::BorrowRectangle(const Tensor &physical, size_t rows, size_t columns) const
    {
        Require(IsRectangular() && Elements(rows, columns) == Count_ && 
            (IsContiguous() || columns == RowColumns_), "Invalid rectangular dense projection geometry");
        const Tensor full = physical.Flat();
        Require(static_cast<size_t>(full.Columns()) == Extent_, 
            "Dense projection has a different physical extent.");
        const size_t start = Start_;
        return Memory::BorrowWritable(full.WriteData() + start, rows, columns, IsContiguous() ? columns : RowStride_,
            (full.ExtentOfTensor() - start), full.Device());
    }

    template<class Scalar>
    void BasicIndexedProjection<Scalar>::Gather(Memory &memory, const Tensor &physical, const Tensor &compact) const
    {
        Transfer<false>(memory, physical, compact);
        memory.CountProjection(Count_ * sizeof(Scalar));
    }

    template<class Scalar>
    void BasicIndexedProjection<Scalar>::Scatter(Memory &memory, const Tensor &physical, const Tensor &compact) const
    {
        Transfer<true>(memory, physical, compact);
        memory.CountProjection(Count_ * sizeof(Scalar));
    }

    template class BasicIndexedProjection<float>;
    template class BasicIndexedProjection<double>;
}
