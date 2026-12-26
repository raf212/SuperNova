// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../State.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{
    size_t Elements(int64_t rows, int64_t columns)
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

    template<class Scalar>
    void ValidateStorage(const BasicDenseTensor<Scalar>& tensor)
    {
        (void)Elements(tensor.Rows(), tensor.Columns());
        if (!tensor.Data() || tensor.RowStride() <= UNSIGNED_ZERO ||
            tensor.ColumnStride() <= UNSIGNED_ZERO ||
            tensor.ExtentOfTensor() == UNSIGNED_ZERO || tensor.ExtentOfTensor() > (SIZE_MAX / sizeof(Scalar)))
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
    template void ValidateStorage(const BasicDenseTensor<float>& tensor);
    template void ValidateStorage(const BasicDenseTensor<double>& tensor);

#if defined (SN_ONEMATH_ENABLED)
    template<class Scalar>
    bool IsContiguous(const BasicDenseTensor<Scalar>& tensor) noexcept
    {
        return tensor.ColumnStride() == 1 && 
        (
            tensor.Rows() == 1 ||
            tensor.RowStride() == tensor.Columns()
        );
    }

    template<class Scalar>
    bool OverLap(const BasicDenseTensor<Scalar>& a, const BasicDenseTensor<Scalar>& b)
    {
        if (OneMathInfo::IsGPU(a.Device()) != OneMathInfo::IsGPU(b.Device())) return false;
        const uintptr_t start_a = reinterpret_cast<uintptr_t>(a.Data());
        const uintptr_t start_b = reinterpret_cast<uintptr_t>(b.Data());
        const auto bytes = [](const BasicDenseTensor<Scalar>& t) -> size_t
        {
            return (static_cast<size_t>(t.Rows() - 1) * t.RowStride() +
                static_cast<size_t>(t.Columns() - 1) * t.ColumnStride() + 1) * sizeof(Scalar);
        };
        return  start_a <= start_b ? (start_b - start_a) < bytes(a) : 
            (start_a - start_b) < bytes(b);
    }

    template<class Scalar>
    void RequireDisJoint(const BasicDenseTensor<Scalar>& out, const BasicDenseTensor<Scalar>& input)
    {
        if (OverLap(out, input)) 
        {
            throw std::invalid_argument("Overlaping dense operands are unsupported for this operation");
        }
    }
#endif
}

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{
    template<class Scalar>
    const KarnelInfoOfDT::TemporalLimits& BasicSyncDenseTensor<Scalar>::StateOfADT::RecurrentLimits()
    {
        if (!Device_.Limits)
        {
            const sycl::device device = ComputeQueue().get_device();
            Device_.Limits.emplace(std::min(
                    device.get_info<sycl::info::device::max_work_group_size>(),
                    device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]
                ),
                device.get_info<sycl::info::device::local_mem_size>()
            );
        }
        return *Device_.Limits;
    }

    template<class Scalar>
    sycl::queue& BasicSyncDenseTensor<Scalar>::StateOfADT::ComputeQueue()
    {
        if (!Device_.Queue || (Gpu() && (
            !Device_.BoundGPUQueue || !Device_.SameQueue()
        ))) throw std::logic_error("Dense arithmetic requires the admitted compute queue.");
        return *Device_.Queue;
    }

    template<class Scalar>
    KarnelView<const Scalar> BasicSyncDenseTensor<Scalar>::StateOfADT::View(const BasicDenseTensor<Scalar>& tensor) const
    {
        if (OneMathInfo::IsGPU(tensor.Device()) != Gpu()) 
        {
            throw std::invalid_argument("Dense tensor residensy differs from selected baclend");
        }
        ValidateStorage(tensor);
        const KarnelView<const Scalar> view{tensor.Data(), tensor.Columns(),
            tensor.RowStride(), tensor.ColumnStride(), IsContiguous(tensor)};

        if (Gpu()) 
        {
            if (!Device_.Queue || !Device_.BoundGPUQueue || !Device_.SameQueue()) 
                throw std::logic_error("Dense device tensor requires an admitted compute queue");
            if (tensor.ArenaIdentity_ == Arena_.Identity) 
            {
                Instrumentation_.Record(Instrumentation_.Counters.Storage.OwnedViewHits);
                return view;
            }
            Instrumentation_.Record(Instrumentation_.Counters.Storage.PointerChecks);
            const auto kind = sycl::get_pointer_type(tensor.Data(), Device_.Queue->get_context());
            if (kind != sycl::usm::alloc::device && kind != sycl::usm::alloc::shared) 
            {
                throw std::invalid_argument("Dense tensor in the compute queue cointext");
            }
            if (sycl::get_pointer_device(tensor.Data(), Device_.Queue->get_context()) != Device_.Queue->get_device())
            {
                throw std::invalid_argument("Dense tensor beloungs to a different device");
            }
        }
        return view;
    }

    template<class Scalar>
    KarnelView<Scalar> BasicSyncDenseTensor<Scalar>::StateOfADT::WriteView(const BasicDenseTensor<Scalar>& tensor) const
    {
        const KarnelView<const Scalar> view = View(tensor);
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

    template<class Scalar>
    void BasicSyncDenseTensor<Scalar>::StateOfADT::TrimScratch()
    {
        constexpr size_t IDLE_FLOAT_BUDGET = (ArenaStats::IdleByteBudget/ sizeof(Scalar));
        if (Arena_.Bytes <= ArenaStats::IdleByteBudget) return;
        size_t remaining = IDLE_FLOAT_BUDGET;
        std::erase_if(Arena_.Allocation, [&](const auto& entry){
            if (entry.second.use_count() != 1) return false;
            if (entry.first <= remaining)
            {
                remaining -= entry.first;
                return false;
            }
            Arena_.Bytes -= entry.first * sizeof(Scalar);
            Instrumentation_.Counters.Storage.ArenaBytes = Instrumentation_.Enabled ? Arena_.Bytes : 0;
            return true;
        });
    }

    template<class Scalar>
    std::shared_ptr<void> BasicSyncDenseTensor<Scalar>::StateOfADT::Allocate(size_t count)
    {
        if (count > SIZE_MAX / sizeof(Scalar)) throw std::length_error("Dense allocation exceeds address space");
        for (auto fit = Arena_.Allocation.lower_bound(count); 
            fit != Arena_.Allocation.end(); fit++) 
        {
            Instrumentation_.Record(Instrumentation_.Counters.Storage.ArenaProbes);
            if (fit->second.use_count() == 1) 
            {
                Instrumentation_.Record(Instrumentation_.Counters.Storage.ArenaReuses);
                return fit->second;
            }
        }
        if (count > ((SIZE_MAX - Arena_.Bytes) / sizeof(Scalar)))
        {
            throw std::bad_alloc{};
        }
        std::shared_ptr<void> owner;
        if (Gpu()) 
        {
            const sycl::queue queue = ComputeQueue();
            Scalar* f_ptr = sycl::malloc_device<Scalar>(count, queue);
            if (!f_ptr) throw std::bad_alloc{};
            owner = std::shared_ptr<void>(f_ptr, [queue](void* data){
                sycl::free(data, queue);
            });
        }
        else 
        {
            owner = std::shared_ptr<void>(new Scalar[count], [](void* data){
                delete []  static_cast<Scalar*>(data);
            });
        }
        Arena_.Allocation.emplace(count, owner);
        Arena_.Bytes += count * sizeof(Scalar);
        if (Instrumentation_.Enabled) 
        {
            ++Instrumentation_.Counters.Storage.ArenaAllocations;
            Instrumentation_.Counters.Storage.ArenaBytes = Arena_.Bytes;
            Instrumentation_.Counters.Storage.PeakArenaBytes = std::max(
                Instrumentation_.Counters.Storage.PeakArenaBytes,
                Instrumentation_.Counters.Storage.ArenaBytes
            );
        }
        return owner;
    }

}
#endif

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{
    using DeviceStats = KarnelInfoOfDT::DeviceStats;
    using UpdateInstrumentCounters = KarnelInfoOfDT::UpdateInstrumentCounters;

    DeviceStats::DeviceStats(DenseMathBackend backend):
        Backend(backend), Profile(InstantProfiller::Set(backend == DenseMathBackend::OneMathCPU))
    {
        if (backend == DenseMathBackend::OneMathCPU) 
        {
            Queue.emplace(sycl::cpu_selector_v, [](const sycl::exception_list& error){
                if (!error.empty()) std::rethrow_exception(*error.begin());
            });
        }
    }

    void KarnelInfoOfDT::InstrumentationStats::Reset(bool enabled, size_t bytes) noexcept
    {
        Enabled = enabled;
        Counters = {};
        if (!Enabled) return;
        Counters.Storage.ArenaBytes = bytes;
        Counters.Storage.PeakArenaBytes = bytes;
    }

    void UpdateInstrumentCounters::GemmPath(DenseGemmPath path, size_t tiles) noexcept
    {
        switch (path) 
        {
            case DenseGemmPath::Single :
                Instrumentation_.Record(Instrumentation_.Counters.Dispatch.SingleGemmPaths);
                break;
            case DenseGemmPath::Direct :
                Instrumentation_.Record(Instrumentation_.Counters.Dispatch.DirectGemmPaths);
                Instrumentation_.Record(Instrumentation_.Counters.Dispatch.DirectGemmTiles, tiles);
                break;
            case DenseGemmPath::Packed:
                Instrumentation_.Record(Instrumentation_.Counters.Dispatch.PackedGemmPaths);
                break;
        }
    }

    void UpdateInstrumentCounters::TemoralPath(bool requested, bool fused, bool tiled) noexcept
    {
        if (tiled) Instrumentation_.Record(Instrumentation_.Counters.Dispatch.TemporalTiledLayers);
        if (!fused)
        {
            Instrumentation_.Record(requested ? Instrumentation_.Counters.Dispatch.TemporalFallbackLayers : 
                Instrumentation_.Counters.Dispatch.TemporalQueueLayers);
        }
    }


}
#endif

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail
{
    template bool IsContiguous(const BasicDenseTensor<float>& tensor) noexcept;
    template bool OverLap(const BasicDenseTensor<float>& a, const BasicDenseTensor<float>& b);
    template void RequireDisJoint(const BasicDenseTensor<float>& out, const BasicDenseTensor<float>& input);
    template bool IsContiguous(const BasicDenseTensor<double>& tensor) noexcept;
    template bool OverLap(const BasicDenseTensor<double>& a, const BasicDenseTensor<double>& b);
    template void RequireDisJoint(const BasicDenseTensor<double>& out, const BasicDenseTensor<double>& input);
    template const KarnelInfoOfDT::TemporalLimits& BasicSyncDenseTensor<float>::StateOfADT::RecurrentLimits();
    template sycl::queue& BasicSyncDenseTensor<float>::StateOfADT::ComputeQueue();
    template KarnelView<const float> BasicSyncDenseTensor<float>::StateOfADT::View(const BasicDenseTensor<float>& tensor) const;
    template KarnelView<float> BasicSyncDenseTensor<float>::StateOfADT::WriteView(const BasicDenseTensor<float>& tensor) const;
    template void BasicSyncDenseTensor<float>::StateOfADT::TrimScratch();
    template std::shared_ptr<void> BasicSyncDenseTensor<float>::StateOfADT::Allocate(size_t count);
    template const KarnelInfoOfDT::TemporalLimits& BasicSyncDenseTensor<double>::StateOfADT::RecurrentLimits();
    template sycl::queue& BasicSyncDenseTensor<double>::StateOfADT::ComputeQueue();
    template KarnelView<const double> BasicSyncDenseTensor<double>::StateOfADT::View(const BasicDenseTensor<double>& tensor) const;
    template KarnelView<double> BasicSyncDenseTensor<double>::StateOfADT::WriteView(const BasicDenseTensor<double>& tensor) const;
    template void BasicSyncDenseTensor<double>::StateOfADT::TrimScratch();
    template std::shared_ptr<void> BasicSyncDenseTensor<double>::StateOfADT::Allocate(size_t count);
}
#endif
