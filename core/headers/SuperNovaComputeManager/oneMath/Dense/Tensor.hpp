// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../OneMathInfo.hpp"
#include "../RNG/RandomGeneration.hpp"
#include "DenseExecutionStats.hpp"


namespace BidirectionalInMemGraph::ComputerDetail 
{
    struct DenseTensor final
    {
    private:
        friend class SyncDenseTensor;
        float* Writable_{};
        const float* Data_{};
        int64_t Rows_{}, Columns_{}, RowStride_{}, ColumnStride_{};
        size_t ExtentOfTensor_{};
        std::shared_ptr<void> Lease_{};
        std::shared_ptr<const void> ArenaIdentity_{};
        DenseMathBackend Device_{};
    public:
        DenseTensor Transpose() const;
        DenseTensor Slice(bool rows, int64_t start, int64_t count) const;
        DenseTensor Flat() const;
        DenseTensor Reshape(int64_t rows, int64_t columns) const;
        DenseTensor PitchedSlice(size_t offset, int64_t rows, int64_t columns, int64_t stride) const;
        // Available only for allocations and explicitly writable borrows.
        float* WriteData() const;
        //constant gatter
        int64_t Rows() const {return Rows_;}
        int64_t Columns() const {return Columns_;}
        int64_t RowStride() const {return RowStride_;}
        int64_t ColumnStride() const {return ColumnStride_;}
        size_t ExtentOfTensor() const {return ExtentOfTensor_;}
        DenseMathBackend Device() const noexcept {return Device_;};
        const float* Data() const noexcept {return Data_;}

        bool operator==(const DenseTensor& other) const noexcept
        {
            return Rows_ == other.Rows_ && Columns_ == other.Columns_;
        }
        bool operator!=(const DenseTensor& other) const noexcept {return !(*this == other);}
    };

    class SyncDenseTensor final
    {
        friend class ArithmetiOfDT;
        friend class ParameterUpdateKernels;
        struct StateOfADT;
        std::unique_ptr<StateOfADT> State_;

    public:
        explicit SyncDenseTensor(DenseMathBackend backend);
        ~SyncDenseTensor();

        SyncDenseTensor(const SyncDenseTensor&) = delete;
        SyncDenseTensor& operator=(const SyncDenseTensor&) = delete;

        static DenseTensor Borrow(const float* data, int64_t rows, int64_t columns, 
            int64_t stride, size_t extent, DenseMathBackend device);
        static DenseTensor BorrowWritable(float* data, int64_t rows, int64_t columns,
            int64_t stride, size_t extent, DenseMathBackend device);
    #if defined (SN_ONEMATH_ENABLED)
        struct CopyBlock final
        {
            DenseTensor Dest, Source;
        };

        DenseTensor Empty(int64_t rows, int64_t columns, bool zero = false);
        // Device transfers are enqueued. Keep host storage alive until Wait().
        DenseTensor Upload(std::span<const float> values, int64_t rows, int64_t columns);
        void Download(const DenseTensor& input, std::span<float> output);
        void Copy(DenseTensor out, const DenseTensor& input);
        void Fill(DenseTensor out, float value);
        DenseTensor Contiguous(const DenseTensor& input);
        void BindQueue(sycl::queue& queue, bool force_cuda_profile = false);
        sycl::queue& ComputeQueue();
        const DenseExecutionPolicy& Policy() const noexcept;
        InstantProfiller Profile() const noexcept;
        void BeginPassCompletion(bool capture) noexcept;
        sycl::event Tail();
        void Wait();
        void Wait(const sycl::event& tail);
        void ResetStats(bool enabled);
        DenseExecutionStats Stats() const noexcept;
        void CountProjection(size_t bytes) noexcept;
        void CountPlan(bool hit) noexcept;
        void CountGemmPath(DenseGemmPath path, size_t tiles) noexcept;
        void CountTemporalPath(bool requested, bool fused, bool tiled) noexcept;
        void CopyBlocks(std::span<const CopyBlock> blocks);
    #endif
    };

    template<class T>
    struct TensorValue
    {
        std::vector<uint32_t> Shape;
        std::vector<T> Data;
    };
}