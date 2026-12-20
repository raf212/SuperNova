// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // An injective map from compact coordinates to one resident parameter,moment, or carried-state buffer. Prepared once per geometry.
    class IndexedProjection final
    {
        std::vector<size_t> Offsets_;
        size_t Extent_;
        size_t Count_{}, Start_{}, RowStride_{}, RowColumns_{};
        std::optional<sycl::queue> Queue_;
        std::shared_ptr<size_t> DeviceOffsets_;

        template<bool Scatter>
        void Transfer(Memory& memory, const Tensor& physical, const Tensor& compact) const;

    public:
        IndexedProjection(size_t start, size_t rows, size_t columns, size_t stride, size_t extent);
        IndexedProjection(Memory& memory, std::vector<size_t> offsets, size_t extent, ComputerDetail::DenseMathBackend backend);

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
}