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
        template<class T>
        struct Work
        {
            KarnelView<T> Dest;
            KarnelView<const T> Source;
            size_t End;
        };

        struct TemporalLimits final
        {
            size_t Lanes{};
            size_t LocalBytes{};
        };

        struct DeviceStats final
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
            
            DeviceStats(DenseMathBackend backend);

            bool SameQueue() const {return Queue && BoundGPUQueue && *Queue == *BoundGPUQueue;}
        };

        struct ArenaStats final
        {
            using AllocationOwner = std::shared_ptr<void>;
            using AllocationMap = std::multimap<size_t, AllocationOwner>;
            static constexpr size_t IdleByteBudget = 256ull * 1024 * 1024;
            AllocationMap Allocation{};
            size_t Bytes{};
            const std::shared_ptr<const void> Identity = std::make_shared<char>();
        };

        struct InstrumentationStats final
        {
            bool Enabled{};
            mutable DenseExecutionStats Counters{};

            constexpr void Record(uint64_t &counter, uint64_t amount = 1) const noexcept
            {
                if (Enabled) counter += amount;
            }

            void Reset(bool enabled, size_t bytes) noexcept;

            DenseExecutionStats Snapshot() const noexcept {return Counters;}
        };

        struct UpdateInstrumentCounters final
        {
        private:
            const InstrumentationStats& Instrumentation_;
        public:
            explicit UpdateInstrumentCounters(InstrumentationStats& is) noexcept: Instrumentation_(is) {}

            constexpr void Optimizer() noexcept {Instrumentation_.Record(Instrumentation_.Counters.Arithmetic.OptimizerGroups);}
            constexpr void PackedGemm(size_t bytes) noexcept {Instrumentation_.Record(
                Instrumentation_.Counters.Transfer.GemmPackBytes, bytes);}
            constexpr void Temporal() noexcept {Instrumentation_.Record(Instrumentation_.Counters.Dispatch.TemporalKernels);}
            constexpr void Gemm() noexcept {Instrumentation_.Record(Instrumentation_.Counters.Arithmetic.GemmCalls);}
            constexpr void Reduction() noexcept {Instrumentation_.Record(Instrumentation_.Counters.Arithmetic.ReductionCalls);}
            constexpr void Plan(bool hit) noexcept {Instrumentation_.Record(hit ? Instrumentation_.Counters.Dispatch.PlanHits :
                Instrumentation_.Counters.Dispatch.PlanBuilds);}
            constexpr void Projection(size_t bytes) noexcept {Instrumentation_.Record(
                Instrumentation_.Counters.Transfer.ProjectionBytes, bytes);}
            void GemmPath(DenseGemmPath path, size_t tiles) noexcept;
            void TemoralPath(bool requested, bool fused, bool tiled) noexcept;
        };
    };

    template<class Scalar>
    struct BasicSyncDenseTensor<Scalar>::StateOfADT : private KarnelInfoOfDT
    {
    private:
        friend class BasicSyncDenseTensor<Scalar>;

        DeviceStats Device_;
        ArenaStats Arena_;
        InstrumentationStats Instrumentation_;
        const DenseExecutionPolicy Policy_ = DenseExecutionPolicy::FromEnvironment();
    public:
        UpdateInstrumentCounters CountUp;
        std::array<std::vector<double>, 3> PreciseGemmScratch;

        StateOfADT(DenseMathBackend backend) : Device_(backend), CountUp(Instrumentation_) {};

        constexpr bool Gpu() const noexcept {return OneMathInfo::IsGPU(Device_.Backend);}
        constexpr bool GroupUpdates() const noexcept {return Policy_.GroupUpdates_.value_or(Device_.Profile.CudaProfile());}
        const TemporalLimits& RecurrentLimits();

        sycl::queue& ComputeQueue();

        KarnelView<const Scalar> View(const BasicDenseTensor<Scalar>& tensor) const;

        KarnelView<Scalar> WriteView(const BasicDenseTensor<Scalar>& tensor) const;

        void TrimScratch();
        
        std::shared_ptr<void> Allocate(size_t count);

        void Submitted(sycl::event event)
        {
            if (Device_.TrackCompletion) Device_.LastSubmission = std::move(event);
        }

        template<class OP>
        void ForEach(size_t count, OP operation)
        {
            Instrumentation_.Record(Instrumentation_.Counters.Arithmetic.ElementwiseCalls);
            if (Gpu()) 
            {
                Submitted(Executor::Submit(ComputeQueue(), 0, count, operation));
                return;
            }
            if (!Executor::CPU(0, count, operation)) 
            {
                throw std::runtime_error("Dense host operation failed");
            }
        }

    };

    template<class Scalar>
    bool IsContiguous(const BasicDenseTensor<Scalar>& tensor) noexcept;

    template<class Scalar>
    bool OverLap(const BasicDenseTensor<Scalar>& a, const BasicDenseTensor<Scalar>& b);

    template<class Scalar>
    void RequireDisJoint(const BasicDenseTensor<Scalar>& out, const BasicDenseTensor<Scalar>& input);

    template<class Scalar>
    inline void RequireSameShape(const BasicDenseTensor<Scalar>& a, const BasicDenseTensor<Scalar>& b)
    {
        if (a != b) throw std::invalid_argument("Dense tensor shape deffer");
    }
#else
    template<class Scalar>
    struct BasicSyncDenseTensor<Scalar>::StateOfADT {};
#endif

    size_t Elements(int64_t rows, int64_t columns);

    template<class Scalar>
    void ValidateStorage(const BasicDenseTensor<Scalar>& tensor);
}