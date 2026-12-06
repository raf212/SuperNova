// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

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

    inline void ValidateStorage(const DenseTensor& tensor)
    {
        (void)Elements(tensor.Rows(), tensor.Columns());
        if (!tensor.Data() || tensor.RowStride() <= UNSIGNED_ZERO ||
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
        if (OneMathInfo::IsGPU(a.Device()) != OneMathInfo::IsGPU(b.Device())) return false;
        const uintptr_t start_a = reinterpret_cast<uintptr_t>(a.Data());
        const uintptr_t start_b = reinterpret_cast<uintptr_t>(b.Data());
        const auto bytes = [](const DenseTensor& t) -> size_t
        {
            return (static_cast<size_t>(t.Rows() - 1) * t.RowStride() +
                static_cast<size_t>(t.Columns() - 1) * t.ColumnStride() + 1) * sizeof(float);
        };
        return  start_a <= start_b ? (start_b - start_a) < bytes(a) : 
            (start_a - start_b) < bytes(b);
    }

    inline void RequireDisJoint(const DenseTensor& out, const DenseTensor& input)
    {
        if (OverLap(out, input)) 
        {
            throw std::invalid_argument("Overlaping dense operands are unsupported for this operation");
        }
    }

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

        explicit StateOfADT(DenseMathBackend backend) : Backend_(backend)
        {
            if (backend == DenseMathBackend::OneMathCPU) 
            {
                Queue_.emplace(sycl::cpu_selector_v, [](const sycl::exception_list& errors){
                    if (!errors.empty()) std::rethrow_exception(errors.front());
                });
            }
        }

        sycl::queue& ComputeQueue()
        {
            if (!Queue_) throw std::logic_error("Dense arithmetic requires the admitted compute queue.");
            return *Queue_;
        }

        KarnelView<const float> View(const DenseTensor& tensor) const
        {
            if (OneMathInfo::IsGPU(tensor.Device()) != Gpu()) 
            {
                throw std::invalid_argument("Dense tensor residensy differs from selected baclend");
            }
            ValidateStorage(tensor);
            if (OneMathInfo::IsGPU(tensor.Device())) 
            {
                if (!Queue_) throw std::logic_error("Dense device tensor requires an admitted compute queue");
                const auto kind = sycl::get_pointer_type(tensor.Data(), Queue_->get_context());
                if (kind != sycl::usm::alloc::device && kind != sycl::usm::alloc::shared) 
                {
                    throw std::invalid_argument("Dense tensor in the compute queue cointext");
                }
                if (sycl::get_pointer_device(tensor.Data(), Queue_->get_context()) != Queue_->get_device())
                {
                    throw std::invalid_argument("Dense tensor beloungs to a different device");
                }
            }
            return {tensor.Data(), tensor.Columns(), 
                tensor.RowStride(), tensor.ColumnStride(), IsContiguous(tensor)};
        }

        KarnelView<float> WriteView(const DenseTensor& tensor) const
        {
            const KarnelView<const float> view = View(tensor);
            const int64_t divisor = std::gcd(tensor.RowStride(), tensor.ColumnStride());
            if (
                (tensor.Rows() - 1) >= (tensor.ColumnStride() / divisor) &&
                (tensor.Columns() - 1) >= (tensor.RowStride() / divisor)
            ) 
            {
                throw std::invalid_argument("Dense destination contains overlaping coordinates.");
            }
            return {tensor.WriteData(), tensor.Columns(), tensor.RowStride(), 
                view.ColumnStride, view.Contiguous};
        }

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

        void TrimScratch()
        {
            constexpr size_t IDLE_FLOAT_BUDGET = 256u * 1024u * (1024u / sizeof(float));
            size_t remaining = IDLE_FLOAT_BUDGET;
            std::erase_if(Arena_, [&](const Allocation& entry){
                if (entry.Owner.use_count() != 1) return false;
                if (entry.Size > remaining) return true;
                remaining -= entry.Size;
                return false;
            });
        }

        std::shared_ptr<void> Allocate(size_t count) 
        {
            auto best = Arena_.end();
            for (auto it = Arena_.begin(); it != Arena_.end(); it++)
            {
                if (it->Owner.use_count() == 1 && it->Size >= count &&
                    (
                        best == Arena_.end() || it->Size < best->Size
                )) 
                {
                    return best->Owner;
                }
            }
            if (best != Arena_.end()) return best->Owner;
            std::shared_ptr<void> owner;
            if (Gpu()) 
            {
                const sycl::queue queue = ComputeQueue();
                float* f_ptr = sycl::malloc_device<float>(count, queue);
                if (!f_ptr) throw std::bad_alloc{};
                owner = std::shared_ptr<void>(f_ptr, [queue](void* data){
                    sycl::free(data, queue);
                });
            }
            else 
            {
                owner = std::shared_ptr<void>(new float[count], [](void* data){
                    delete []  static_cast<float*>(data);
                });
            }
            Arena_.push_back({owner, count});
            return owner;
        }

    };
#else
    struct SyncDenseTensor::StateOfADT {};
#endif
}