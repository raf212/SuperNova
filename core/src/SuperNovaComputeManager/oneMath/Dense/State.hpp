// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Policy.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{
#if  defined (SN_ONEMATH_ENABLED)
    template<class T>
    struct KarnelView final
    {
        T* Data;
        int64_t Columns, RowStride, ColumnStride;
        bool Contiguous;

        T& operator[](size_t i) const
        {
            return Data[Contiguous ? i : ((i / Columns) * RowStride) + ((i % Columns) * ColumnStride)];
        }
    };

    struct KarnelInfoOfDT
    {
    protected:

        struct TemporalLimits final
        {
            size_t Lanes{};
            size_t LocalBytes{};
        };

    public:

        struct DeviceStates final
        {
            const DenseMathBackend Backend;
            InstantProfiller Profile;

            // Active execution queue.
            std::optional<sycl::queue> Queue{};
            // Original admitted GPU queue.
            std::optional<sycl::queue> BoundGPUQueue{};
            //Asynchronous completion trackinng
            std::optional<sycl::event> LastSubmission{};
            bool TrackCompletion{};
            //Cached hardware capabilities
            std::optional<TemporalLimits> Limits{};
            
            DeviceStates(DenseMathBackend backend);
        };

        struct ArenaStates final
        {
            using AllocationOwner = std::shared_ptr<void>;
            using AllocationMap = std::multimap<size_t, AllocationOwner>;
            static constexpr size_t IdleByteBudget = 256ull * 1024 * 1024;
            AllocationMap Allocation{};
            size_t Bytes{};
            const std::shared_ptr<const void> Identity = std::make_shared<char>();
        };

        struct InstrumentationStates final
        {
            bool Enabled{};
            mutable DenseExecutionStates Counters{};

            void Record(uint64_t DenseExecutionStates::*counter, uint64_t amount = 1) const noexcept
            {
                if (Enabled) Counters.*counter += amount;
            }

            void Reset(bool enabled, size_t bytes) noexcept;

            DenseExecutionStates Snapshot() const noexcept {return Counters;}
        };
    };

    struct SyncDenseTensor::StateOfADT : private KarnelInfoOfDT
    {
    private:
        friend class SyncDenseTensor;

        DeviceStates Device_;
        ArenaStates Arena_;
        InstrumentationStates Instrumentation_;
        const DenseExecutionPolicy Policy_ = DenseExecutionPolicy::FromEnvironment();
    public:

        constexpr bool Gpu() const noexcept {return OneMathInfo::IsGPU(Device_.Backend);}

        StateOfADT(DenseMathBackend backend) : Device_(backend) {};

        sycl::queue& ComputeQueue();

        KarnelView<const float> View(const DenseTensor& tensor) const;

        KarnelView<float> WriteView(const DenseTensor& tensor) const;

        void TrimScratch();
        
        std::shared_ptr<void> Allocate(size_t count);

        template<class OP>
        void ForEach(size_t count, OP operation)
        {
            if (Gpu()) 
            {
                Executor::Submit(ComputeQueue(), 0, count, operation);
                return;
            }
            if (!Executor::CPU(0, count, operation)) 
            {
                throw std::runtime_error("Dense host operation failed");
            }
        }

    };

    bool IsContiguous(const DenseTensor& tensor) noexcept;

    bool OverLap(const DenseTensor& a, const DenseTensor& b);

    void RequireDisJoint(const DenseTensor& out, const DenseTensor& input);

    inline void RequireSameShape(const DenseTensor& a, const DenseTensor& b)
    {
        if (a != b) throw std::invalid_argument("Dense tensor shape deffer");
    }
#else
    struct SyncDenseTensor::StateOfADT {};
#endif

    size_t Elements(int64_t rows, int64_t columns);

    void ValidateStorage(const DenseTensor& tensor);
}