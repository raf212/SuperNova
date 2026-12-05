// Copyright (c) 2025 Rifatul Majumder
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph::ComputerDetail 
{

    inline constexpr size_t Elements(int64_t rows, int64_t columns)
    {
        if (rows <= UNSIGNED_ZERO || columns <= UNSIGNED_ZERO || 
            rows > std::numeric_limits<int64_t>::max() / columns ||
            static_cast<uint64_t>(rows * columns) > (SIZE_MAX / sizeof(float))
        )
        {
            throw std::invalid_argument("Invalid dense tensor dimension");
        }
        return static_cast<size_t>(rows * columns);
    }

    inline void ValidateStorage(const DenseTensor& tensor, const float* data)
    {
        (void)Elements(tensor.Rows(), tensor.Columns());
        if (!data || tensor.RowStride() <= UNSIGNED_ZERO ||
            tensor.ColumnStride() <= UNSIGNED_ZERO ||
            tensor.ExtentOfTensor() == UNSIGNED_ZERO || tensor.ExtentOfTensor() > (SIZE_MAX / sizeof(float))) 
        {
            throw std::invalid_argument("Invalid Dense tensor storage");
        }
        const size_t row_stride = static_cast<size_t>(tensor.RowStride());
        const size_t column_stride = static_cast<size_t>(tensor.ColumnStride());
        const size_t rows = static_cast<size_t>(tensor.Rows() - 1);
        const size_t columns = static_cast<size_t>(tensor.Columns() -1);
        const size_t last = tensor.ExtentOfTensor() - 1;
        if (
            rows > (last / row_stride) || 
            columns > (last - rows * row_stride) / column_stride
        ) 
        {
            throw std::invalid_argument("Dense tensor exceeds its storage.");
        }
    }

    inline void RequireSameShape(const DenseTensor& a, const DenseTensor& b)
    {
        if (a != b) throw std::invalid_argument("Dense tensor shape deffer");
    }

#if  defined (SN_ONEMATH_ENABLED)

    struct KarnelView final
    {
        float* Data;
        int64_t Columns, RowStride, ColumnStride;

        float& operator[](size_t i) const
        {
            return Data[((i / Columns) * RowStride) + ((i % Columns) * ColumnStride)];
        }
    };

    inline bool IsContiguous(const DenseTensor& tensor) noexcept
    {
        return tensor.ColumnStride() == 1 && 
        (
            tensor.Rows() == 1 ||
            tensor.RowStride() == tensor.Columns()
        );
    }

    inline bool OverLap(const DenseTensor& a, const DenseTensor& b)
    {
        if (a.Device() != b.Device()) return false;
        const uintptr_t start_a = reinterpret_cast<uintptr_t>(a.Data());
        const uintptr_t start_b = reinterpret_cast<uintptr_t>(b.Data());
        const auto bytes = [](const DenseTensor& t) -> size_t
        {
            return ((static_cast<size_t>(t.Rows() - 1) * t.RowStride()) +
                (static_cast<size_t>(t.Columns() - 1) * (t.ColumnStride() + 1)));
        };
        return  start_a <= start_b ? (start_b - start_a) < bytes(a) : 
            (start_a - start_b) < bytes(b);
    }

    struct SyncDenseTensor::StateOfADT 
    {
        struct Allocation final
        {
            std::shared_ptr<void> Owner;
            size_t Size;
        };

        DenseMathBackend Backend;
        std::optional<sycl::queue> Queue;
        std::vector<Allocation> Arena;

        constexpr bool Gpu() const noexcept
        {
            return Backend == DenseMathBackend::OneMathGPU ||
                Backend == DenseMathBackend::CpuAndGpu;
        }

        explicit StateOfADT(DenseMathBackend backend) : Backend(backend)
        {
            if (backend == DenseMathBackend::OneMathCPU) 
            {
                Queue.emplace(sycl::cpu_selector_v, [](const sycl::exception_list& errors){
                    if (!errors.empty()) std::rethrow_exception(errors.front());
                });
            }
        }
    };
#endif
}