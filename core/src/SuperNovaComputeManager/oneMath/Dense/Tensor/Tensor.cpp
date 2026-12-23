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

    DenseTensor DenseTensor::Reshape(int64_t rows, int64_t columns) const
    {
        DenseTensor next = Flat();
        if (Elements(rows, columns) != static_cast<size_t>(next.Columns())) 
        {
            throw std::invalid_argument("Dense reshape changes its element count.");
        }
        next.Rows_ = rows;
        next.Columns_ = next.RowStride_ = columns;
        return next;
    }

    DenseTensor DenseTensor::PitchedSlice(size_t offset, int64_t rows, int64_t columns, int64_t stride) const
    {
        DenseTensor next = Flat();
        const size_t extent = static_cast<size_t>(next.Columns());
        if (offset >= extent || stride < columns) 
        {
            throw std::invalid_argument("Invalid pitched dense slice");
        }
        next.Data_ += offset;
        if (next.WriteData()) next.Writable_ += offset;
        next.Rows_ = rows;
        next.Columns_ = columns;
        next.RowStride_ = stride;
        next.ExtentOfTensor_ = extent - offset;
        ValidateStorage(next);
        return next;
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
        if (State_->Device_.BoundGPUQueue) 
        {
            State_->Device_.BoundGPUQueue->wait();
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
            columns, count, State_->Device_.Backend);
        view.Lease_ = std::move(allocation);
        if (State_->Gpu()) view.ArenaIdentity_ = State_->Arena_.Identity;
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
            State_->Submitted(ComputeQueue().memcpy(result_view.WriteData(), host_view.Data(), 
                (result_view.ExtentOfTensor() * sizeof(float))));
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.UploadCalls);
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.UploadBytes, 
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
            const size_t bytes = out.ExtentOfTensor() * sizeof(float);
            State_->Submitted(ComputeQueue().memcpy(out.WriteData(), contigious.Data_, bytes));
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.DownloadCalls);
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.DownloadBytes, bytes);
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
        const size_t bytes = count * sizeof(float);
        if (!State_->Gpu() && src.Contiguous && dst.Contiguous)
        {
            std::memmove(dst.Data, src.Data, count * sizeof(float));
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.HostCopyBytes, bytes);
            return;
        }
        if (dst.Data == src.Data && dst.RowStride == src.RowStride &&
            dst.ColumnStride == src.ColumnStride) return;
        if (OverLap(out, input))
        {
            throw std::invalid_argument("Overlapping Dense copy operands are unsupported.");
        }
        State_->Instrumentation_.Record(State_->Gpu() ?
            State_->Instrumentation_.Counters.Transfer.DeviceCopyBytes :
            State_->Instrumentation_.Counters.Transfer.HostCopyBytes, 
            bytes
        );
        if (State_->Gpu() && src.Contiguous && dst.Contiguous)
        {
            State_->Submitted(ComputeQueue().memcpy(dst.Data, src.Data, bytes));
            return;
        }
        if (!State_->Gpu() && src.ColumnStride == 1 && dst.ColumnStride == 1) 
        {
            const size_t row_bytes = static_cast<size_t>(out.Columns() * sizeof(float));
            for (int64_t row = 0; row < out.Rows(); row++) std::memcpy(
                dst.Data + (row * dst.RowStride), src.Data + (row * src.RowStride), row_bytes
            );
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
            
            if (State_->Gpu()) State_->Submitted(ComputeQueue().fill(
                dst.Data, value, count
            ));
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

    void SyncDenseTensor::BindQueue(sycl::queue &queue, bool force_cuda_profile)
    {
        if (State_->Device_.Queue) 
        {
            if (ComputeQueue() != queue)
            {
                throw std::logic_error("Dense arena queue changed");
            }
            return;
        }
        std::optional<PCIVendorID> vendor = OneMathInfo::SupportsOneMathGPU(queue.get_device());
        if (!State_->Gpu() || !queue.is_in_order() || 
            !vendor.has_value())
        {
            throw std::logic_error("Dense execution requires its in-order USM queue");
        }

        State_->Device_.Profile = InstantProfiller::Set(false, vendor.value(), force_cuda_profile);
        State_->Device_.BoundGPUQueue = queue;
        State_->Device_.Queue = queue;
    }

    const DenseExecutionPolicy& SyncDenseTensor::Policy() const noexcept
    {
        return State_->Policy_;
    }

    InstantProfiller SyncDenseTensor::Profile() const noexcept
    {
        return State_->Device_.Profile;
    }

    void SyncDenseTensor::BeginPassCompletion(bool capture) noexcept
    {
        State_->Device_.LastSubmission.reset();
        State_->Device_.TrackCompletion = capture;
    }

    sycl::event SyncDenseTensor::Tail()
    {
        State_->Device_.TrackCompletion = false;
        if (std::optional<sycl::event> last = std::exchange(
            State_->Device_.LastSubmission, std::nullopt)) 
        {
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Completion.ReusedCompletionEvents);
            return std::move(*last);
        }
        State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Completion.CompletionMarkers);
        return ComputeQueue().single_task([]{});
    }

    sycl::queue& SyncDenseTensor::ComputeQueue()
    {
        return State_->ComputeQueue();
    }

    void SyncDenseTensor::Wait()
    {
        if (State_->Gpu() && State_->Device_.Queue) 
        {
            ComputeQueue().wait_and_throw();
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Completion.CompletionWaits);
        }
        State_->TrimScratch();
    }

    void SyncDenseTensor::Wait(const sycl::event &tail)
    {
        sycl::event completion = tail;
        completion.wait_and_throw();
        State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Completion.CompletionWaits);
        State_->TrimScratch();
    }

    void SyncDenseTensor::ResetStats(bool enabled)
    {
        State_->Instrumentation_.Enabled = enabled;
        State_->Instrumentation_.Counters = {};
        if (!enabled) return;
        State_->Instrumentation_.Counters.Storage.ArenaBytes = State_->Arena_.Bytes;
        State_->Instrumentation_.Counters.Storage.PeakArenaBytes = State_->Arena_.Bytes;
    }

    DenseExecutionStats SyncDenseTensor::Stats() const noexcept
    {
        return State_->Instrumentation_.Counters;
    }

    void SyncDenseTensor::CountGemmPath(DenseGemmPath path, size_t tiles) noexcept
    {
        State_->CountUp.GemmPath(path, tiles);
    }

    void SyncDenseTensor::CountTemporalPath(bool requested, bool fused, bool tiled) noexcept
    {
        State_->CountUp.TemoralPath(requested, fused, tiled);
    }

    void SyncDenseTensor::CountPlan(bool hit) noexcept {State_->CountUp.Plan(hit);}

    void SyncDenseTensor::CountProjection(size_t bytes) noexcept {return State_->CountUp.Projection(bytes);}

    void SyncDenseTensor::CopyBlocks(std::span<const CopyBlock> blocks)
    {
        using Work = KarnelInfoOfDT::Work<float>;
        constexpr size_t MAX_GROUP = 4; //unreliable
        std::array<Work, MAX_GROUP> items{};
        const auto Overlaps___ = [](const CopyBlock& block, const CopyBlock& other)
        {
            return OverLap(block.Dest, other.Dest) || OverLap(block.Dest, other.Source) ||
                OverLap(block.Source, other.Dest);
        };

        for (size_t start = 0; start < blocks.size();) 
        {
            size_t count = 0, total = 0;
            while (count < MAX_GROUP && count < (blocks.size() - start)) 
            {
                const CopyBlock& block =  blocks[start + count];
                RequireSameShape(block.Dest, block.Source);
                Work item{
                    State_->WriteView(block.Dest),
                    State_->View(block.Source), 0
                };
                if (OverLap(block.Dest, block.Source)) break;
                const size_t elements = Elements(block.Source.Rows(), block.Source.Columns());
                const std::span preceding = blocks.subspan(start, count);
                if (elements > ((SIZE_MAX / (sizeof(float)) - total)) ||
                    std::any_of(preceding.begin(), preceding.end(), [&](const CopyBlock& other){
                        return Overlaps___(block, other);
                })) break;
                total += elements;
                item.End = total;
                items[count++] = item;
            }
            if (count <= 1) 
            {
                Copy(blocks[start].Dest, blocks[start].Source);
                start++;
                continue;
            }
            State_->ForEach(total, [=](size_t i){
                size_t block = 0;
                while (i >= items[block].End) block++;
                const size_t coordinate = i - (block ? items[block - 1].End : 0);
                items[block].Dest[coordinate] = items[block].Source[coordinate];
            });
            State_->Instrumentation_.Record(State_->Instrumentation_.Counters.Transfer.PackedCopyGroups);
            State_->Instrumentation_.Record(State_->Gpu() ? State_->Instrumentation_.Counters.Transfer.DeviceCopyBytes :
                State_->Instrumentation_.Counters.Transfer.HostCopyBytes, (total * sizeof(float)));
            start += count;
        }
    }
#endif
}