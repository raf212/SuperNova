// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

#include "../State.hpp"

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
        ValidateStorage(*this);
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
        ValidateStorage(*this);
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
            return;
        }
    #else
        (void)backend;
    #endif
        throw std::invalid_argument("Requsted backend configuration in unavailavle");
    }

    SyncDenseTensor::~SyncDenseTensor()
    {
    #if defined (SN_ONEMATH_ENABLED)
        if (State_->Gpu() && State_->Queue_) 
        {
            State_->Queue_->wait();
        }
    #endif
    }

    DenseTensor SyncDenseTensor::Borrow(const float *data, int64_t rows, int64_t columns, 
        int64_t stride, size_t extent, DenseMathBackend device)
    {
        DenseTensor view;
        view.Data_ = data;
        view.Rows_ = rows;
        view.Columns_ = columns;
        view.RowStride_ = stride;
        view.ColumnStride_ = 1;
        view.ExtentOfTensor_ = extent;
        view.Device_ = device;
        ValidateStorage(view);
        if (stride < columns) 
        {
            throw std::invalid_argument("Dense borrowed rows overlap");
        }
        return view;
    }

    DenseTensor SyncDenseTensor::BorrowWritable(float *data, int64_t rows, int64_t columns, 
        int64_t stride, size_t extent, DenseMathBackend device)
    {
        DenseTensor view = Borrow(data, rows, columns, stride, extent, device);
        view.Writable_ = data;
        return view;
    }

#if defined (SN_ONEMATH_ENABLED)
    DenseTensor SyncDenseTensor::Empty(int64_t rows, int64_t columns, bool zero)
    {
        const size_t count = Elements(rows, columns);
        std::shared_ptr<void> allocation = State_->Allocate(count);
        DenseTensor view = BorrowWritable(static_cast<float*>(allocation.get()), rows, columns,
            columns, count, State_->Backend_);
        view.Lease_ = std::move(allocation);
        if (zero) Fill(view, 0);
        return view;
    }

    DenseTensor SyncDenseTensor::Upload(std::span<const float> values, int64_t rows, int64_t columns)
    {
        const DenseTensor host_view = Borrow(values.data(), rows, columns, 
            columns, values.size(), DenseMathBackend::OneMathCPU);
        if (State_->Gpu()) 
        {
            DenseTensor result_view = Empty(rows, columns);
            State_->ComputeQueue().memcpy(result_view.WriteData(), host_view.Data(), 
                (result_view.ExtentOfTensor() * sizeof(float)));
            return result_view;
        }
        return host_view;
    }

    void SyncDenseTensor::Download(const DenseTensor &input, std::span<float> output)
    {
        State_->View(input);
        if (output.size() != Elements(input.Rows(), input.Columns())) 
        {
            throw std::invalid_argument("Dense download destination size differs");
        }
        DenseTensor out = BorrowWritable(output.data(), input.Rows(), input.Columns(), 
            input.Columns(), output.size(), DenseMathBackend::OneMathCPU);
        if (OneMathInfo::IsGPU(input.Device())) 
        {
            const DenseTensor contigious = Contiguous(input);
            State_->ComputeQueue().memcpy(out.WriteData(), contigious.Data_, (out.ExtentOfTensor() * sizeof(float)));
            return;
        }
        Copy(out, input);
    }

    void SyncDenseTensor::Copy(DenseTensor out, const DenseTensor& input)
    {
        RequireSameShape(out, input);
        const KarnelView src = State_->View(input);
        const KarnelView dst = State_->WriteView(out);
        const size_t count = Elements(out.Rows(), out.Columns());
        if (!State_->Gpu() && src.Contiguous && dst.Contiguous)
        {
            std::memmove(dst.Data, src.Data, count * sizeof(float));
            return;
        }
        if (dst.Data == src.Data && dst.RowStride == src.RowStride &&
            dst.ColumnStride == src.ColumnStride) return;
        if (OverLap(out, input))
        {
            throw std::invalid_argument("Overlapping Dense copy operands are unsupported.");
        }
        if (State_->Gpu() && src.Contiguous && dst.Contiguous)
        {
            State_->ComputeQueue().memcpy(dst.Data, src.Data, count * sizeof(float));
            return;
        }
        State_->ForEach(count, [=](size_t i){ dst[i] = src[i]; });
    }

    void SyncDenseTensor::Fill(DenseTensor out, float value)
    {
        const KarnelView dst = State_->WriteView(out);
        const size_t count = Elements(out.Rows(), out.Columns());
        if (dst.Contiguous) 
        {
            if (OneMathInfo::IsGPU(out.Device())) State_->ComputeQueue().fill(
                dst.Data, value, count
            );
            else
            {
                std::fill_n(dst.Data, count, value);
            }
            return;
        }
        State_->ForEach(count, [=](size_t i){
            dst[i] = value;
        });
    }

    DenseTensor SyncDenseTensor::Contiguous(const DenseTensor &input)
    {
        State_->View(input);
        if (IsContiguous(input)) return input;
        DenseTensor out_view = Empty(input.Rows(), input.Columns());
        Copy(out_view, input);
        return out_view;
    }

    void SyncDenseTensor::BindQueue(sycl::queue &queue)
    {
        if (!State_->Gpu() || !queue.is_in_order() || 
            !OneMathInfo::SupportsOneMathGPU(queue.get_device()))
        {
            throw std::logic_error("Dense execution requires its in-order USM queue");
        }
        if (State_->Queue_ && *State_->Queue_ != queue) 
        {
            throw std::logic_error("Dense arena queue changed.");
        }
        if (!State_->Queue_) State_->Queue_ = queue;
    }

    sycl::event SyncDenseTensor::Tail()
    {
        return State_->ComputeQueue().single_task([]{});
    }

    sycl::queue& SyncDenseTensor::ComputeQueue()
    {
        return State_->ComputeQueue();
    }

    void SyncDenseTensor::Wait()
    {
        if (State_->Gpu() && State_->Queue_) State_->Queue_->wait_and_throw();
        State_->TrimScratch();
    }

    void SyncDenseTensor::Wait(const sycl::event &tail)
    {
        sycl::event completion = tail;
        completion.wait_and_throw();
    }

#endif
}