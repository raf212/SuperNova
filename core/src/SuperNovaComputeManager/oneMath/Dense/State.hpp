// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Policy.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{

    size_t Elements(int64_t rows, int64_t columns);

    void ValidateStorage(const DenseTensor& tensor);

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

    bool IsContiguous(const DenseTensor& tensor) noexcept;

    bool OverLap(const DenseTensor& a, const DenseTensor& b);

    void RequireDisJoint(const DenseTensor& out, const DenseTensor& input);

    inline void RequireSameShape(const DenseTensor& a, const DenseTensor& b)
    {
        if (a != b) throw std::invalid_argument("Dense tensor shape deffer");
    }

    struct SyncDenseTensor::StateOfADT 
    {
    private:
        friend class SyncDenseTensor;
        struct Allocation final
        {
            std::shared_ptr<void> Owner;
            size_t Size;
        };

        DenseMathBackend Backend_;
        std::optional<sycl::queue> Queue_;
        std::vector<Allocation> Arena_;
    public:

        constexpr bool Gpu() const noexcept {return OneMathInfo::IsGPU(Backend_);}

        StateOfADT(DenseMathBackend backend);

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
#else
    struct SyncDenseTensor::StateOfADT {};
#endif
}