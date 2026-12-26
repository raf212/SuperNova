// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../OneMathInfo.hpp"
#include "../RNG/RandomGeneration.hpp"
#include "DenseExecutionStats.hpp"
#if defined(SN_ONEMATH_ENABLED)
    #include <oneapi/math/types.hpp>
#endif


namespace BidirectionalInMemGraph::ComputerDetail 
{
    // Input storage and optimizer arithmetic are independent. Integer inputs
    // are numeric values, with no implicit quantization scale or zero point.
    template<class T>
    concept TrainingInput = std::is_same_v<T, float> || std::is_same_v<T, double> ||
        (std::is_integral_v<T> && !std::is_same_v<T, bool> && sizeof(T) <= 8)
    #if defined(SN_ONEMATH_ENABLED)
        || std::is_same_v<T, sycl::half> || std::is_same_v<T, oneapi::math::bfloat16>
    #endif
        ;

    template<TrainingInput T>
    using TrainingScalar = std::conditional_t<std::is_same_v<T, double> ||
        (std::is_integral_v<T> && sizeof(T) > 4), double, float>;

    template<class Scalar> class BasicSyncDenseTensor;
    template<class Scalar> class BasicArithmetiOfDT;
    template<class Scalar> class BasicParameterUpdateKernels;

    template<class Scalar>
    struct BasicDenseTensor final
    {
        static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);
    private:
        friend class BasicSyncDenseTensor<Scalar>;
        Scalar* Writable_{};
        const Scalar* Data_{};
        int64_t Rows_{}, Columns_{}, RowStride_{}, ColumnStride_{};
        size_t ExtentOfTensor_{};
        std::shared_ptr<void> Lease_{};
        std::shared_ptr<const void> ArenaIdentity_{};
        DenseMathBackend Device_{};
    public:
        BasicDenseTensor<Scalar> Transpose() const;
        BasicDenseTensor<Scalar> Slice(bool rows, int64_t start, int64_t count) const;
        BasicDenseTensor<Scalar> Flat() const;
        BasicDenseTensor<Scalar> Reshape(int64_t rows, int64_t columns) const;
        BasicDenseTensor<Scalar> PitchedSlice(size_t offset, int64_t rows, int64_t columns, int64_t stride) const;
        // Available only for allocations and explicitly writable borrows.
        Scalar* WriteData() const;
        int64_t Rows() const {return Rows_;}
        int64_t Columns() const {return Columns_;}
        int64_t RowStride() const {return RowStride_;}
        int64_t ColumnStride() const {return ColumnStride_;}
        size_t ExtentOfTensor() const {return ExtentOfTensor_;}
        DenseMathBackend Device() const noexcept {return Device_;};
        const Scalar* Data() const noexcept {return Data_;}

        bool operator==(const BasicDenseTensor<Scalar>& other) const noexcept
        {
            return Rows_ == other.Rows_ && Columns_ == other.Columns_;
        }
        bool operator!=(const BasicDenseTensor<Scalar>& other) const noexcept {return !(*this == other);}
    };

    template<class Scalar>
    class BasicSyncDenseTensor final
    {
        friend class BasicArithmetiOfDT<Scalar>;
        friend class BasicParameterUpdateKernels<Scalar>;
        struct StateOfADT;
        std::unique_ptr<StateOfADT> State_;

    public:
        explicit BasicSyncDenseTensor(DenseMathBackend backend);
        ~BasicSyncDenseTensor();

        BasicSyncDenseTensor(const BasicSyncDenseTensor<Scalar>&) = delete;
        BasicSyncDenseTensor<Scalar>& operator=(const BasicSyncDenseTensor<Scalar>&) = delete;

        static BasicDenseTensor<Scalar> Borrow(const Scalar* data, int64_t rows, int64_t columns,
            int64_t stride, size_t extent, DenseMathBackend device);
        static BasicDenseTensor<Scalar> BorrowWritable(Scalar* data, int64_t rows, int64_t columns,
            int64_t stride, size_t extent, DenseMathBackend device);
    #if defined (SN_ONEMATH_ENABLED)
        struct CopyBlock final
        {
            BasicDenseTensor<Scalar> Dest, Source;
        };

        BasicDenseTensor<Scalar> Empty(int64_t rows, int64_t columns, bool zero = false);
        // Device transfers are enqueued. Keep host storage alive until Wait().
        BasicDenseTensor<Scalar> Upload(std::span<const Scalar> values, int64_t rows, int64_t columns);

        // Unlike Upload, the returned tensor owns its converted values. A staging
        // buffer must survive the asynchronous copy even if the caller drops the input.
        template<TrainingInput Input>
        BasicDenseTensor<Scalar> UploadTraining(std::span<const Input> values, int64_t rows, int64_t columns)
        {
            if (rows <= 0 || columns <= 0 || rows > INT64_MAX / columns ||
                static_cast<uint64_t>(rows * columns) != values.size())
                throw std::invalid_argument("Dense training input shape differs from its storage");
            auto result = Empty(rows, columns);
            const auto convert = [](Input value) { return static_cast<Scalar>(value); };
            if (OneMathInfo::IsGPU(result.Device()))
            {
                std::vector<Scalar> staged(values.size());
                std::transform(values.begin(), values.end(), staged.begin(), convert);
                ComputeQueue().memcpy(result.WriteData(), staged.data(), staged.size() * sizeof(Scalar)).wait_and_throw();
            }
            else
            {
                std::transform(values.begin(), values.end(), result.WriteData(), convert);
            }
            return result;
        }

        void Download(const BasicDenseTensor<Scalar>& input, std::span<Scalar> output);
        void Copy(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar>& input);
        void Fill(BasicDenseTensor<Scalar> out, Scalar value);
        BasicDenseTensor<Scalar> Contiguous(const BasicDenseTensor<Scalar>& input);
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
    template<TrainingInput Input>
    using TrainingTensor = BasicDenseTensor<TrainingScalar<Input>>;

    template<TrainingInput Input>
    using TrainingMemory = BasicSyncDenseTensor<TrainingScalar<Input>>;

    using DenseTensor = BasicDenseTensor<float>;
    using SyncDenseTensor = BasicSyncDenseTensor<float>;
}
