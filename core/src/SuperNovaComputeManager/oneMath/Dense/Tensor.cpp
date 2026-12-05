// Copyright (c) 2025 Rifatul Majumder
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

#include "State.hpp"

//Implimentation of DenseTensor
namespace BidirectionalInMemGraph::ComputerDetail
{
    DenseTensor DenseTensor::Transpose() const
    {
        DenseTensor next = *this;
        std::swap(next.Rows_, next.Columns_);
        std::swap(next.RowStride_, next.ColumnStride_);
        return next;
    }

    DenseTensor DenseTensor::Slice(bool rows, int64_t start, int64_t count) const
    {
        ValidateStorage(*this, Data_);
        const int64_t size = rows ? Rows_ : Columns_;
        if (start < UNSIGNED_ZERO || count <= UNSIGNED_ZERO ||  start > size ||
            count > (size - start)) 
        {
            throw std::invalid_argument("Invalid dense tensor slice");
        }
        const size_t offset = static_cast<size_t>(start) * (rows ? RowStride_ : ColumnStride_);
        if (offset >= ExtentOfTensor_) throw std::invalid_argument(
            "Dense tensor slice exceeds storage"
        );
        DenseTensor next = *this;
        next.Data_ += offset;
        if (next.Writable_) next.Writable_ += offset;
        next.ExtentOfTensor_ -= offset;
        (rows ? next.Rows_ : next.Columns_) = count;
        return next;
    }

    DenseTensor DenseTensor::Flat() const
    {
        if (ColumnStride_ != 1 || (Rows_ > 1 && RowStride_ != Columns_)) 
        {
            throw std::invalid_argument("Dense flatten requires contigious storage.");
        }
        ValidateStorage(*this, Data_);
        const int64_t count = static_cast<int64_t>(Elements(Rows_, Columns_));
        DenseTensor next = * this;
        next.Rows_ = 1;
        next.Columns_ = next.RowStride_ = count;
        return next;
    }

    float* DenseTensor::WriteData() const
    {
        if (!Writable_ || Writable_ != Data_) 
        {
            throw std::invalid_argument("Dense destination is readonly");
        }
        return Writable_;
    }
}

//Implimentation of SyncDenseTensor
namespace BidirectionalInMemGraph::ComputerDetail
{
    SyncDenseTensor::SyncDenseTensor(DenseMathBackend backend)
    {
    #if defined (SN_ONEMATH_ENABLED)
        bool has_cpu = false;
        bool has_gpu = false;
        if (OneMathInfo::HasOneMathCPU()) has_cpu = true;
        if (OneMathInfo::HasOneMathGPU()) has_gpu = true;
        if (
            (backend == DenseMathBackend::OneMathCPU && has_cpu) ||
            (backend == DenseMathBackend::OneMathGPU && has_gpu) ||
            (backend == DenseMathBackend::CpuAndGpu && has_cpu && has_gpu)
        ) 
        {
            State_ = std::make_unique<StateOfADT>(backend);
        }
    #else
        (void)backend;
    #endif
        throw std::invalid_argument("Requsted backend configuration in unavailavle");
    }

    SyncDenseTensor::~SyncDenseTensor()
    {
    #if defined (SN_ONEMATH_ENABLED)
        if (State_->Gpu() && State_->Queue) 
        {
            State_->Queue->wait();
        }
    #endif
    }

#if defined (SN_ONEMATH_ENABLED)
    DenseTensor SyncDenseTensor::Empty(int64_t rows, int64_t columns, bool zero)
    {
        const size_t count = Elements(rows, columns);
    }

#endif
}