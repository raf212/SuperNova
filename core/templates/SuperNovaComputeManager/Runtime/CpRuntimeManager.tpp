// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined (SN_ACPP_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail
{
    template<class DT>
    bool StagedRange<DT>::PrepareStage()
    {
        const std::optional<uint64_t> bytes = Memory::ByteCount<U>(Range_.Count);
        if (!bytes.has_value() ||!Range_.Host || Range_.Count == UNSIGNED_ZERO) 
        {
            return false;
        }
        
        uint64_t alignment = std::max(alignof(U), uint64_t{ADS::CACELINE_SIZE_IN_BYTES});

        if constexpr (AtomicTypeSupport<U>()) 
        {
            using Atomic = sycl::atomic_ref<U, sycl::memory_order::relaxed, 
                sycl::memory_scope::device, sycl::access::address_space::global_space>;

            alignment = std::max(alignment, uint64_t{Atomic::required_alignment});
        }

        Local_ = sycl::aligned_alloc_device<U>(
            alignment,
            Range_.Count,
            *Device_.ComputeQueuePtr()
        );
        if (!Local_) return false;

        if (Range_.Access != CDV::NumericalAccess::WRITE) {
            Device_.ComputeQueuePtr()->memcpy(
                Local_, 
                Range_.Host, 
                *bytes
            );
        }
        return true;
    }

    template<class DT>
    bool StagedRange<DT>::Download() 
    {
        if constexpr (std::is_const_v<DT>) return true;
        else
        {
            if (Range_.Access == CDV::NumericalAccess::READ) return true;
            
            const std::optional<uint64_t> bytes = Memory::ByteCount<U>(Range_.Count);
            if (!bytes.has_value() ||!Range_.Host || !Local_) 
            {
                return false;
            }
            Device_.ComputeQueuePtr()->memcpy(
                Range_.Host,
                Local_,
                *bytes
            );
            return true;
        }
    }
}
#endif

namespace BidirectionalInMemGraph::ComputerDetail
{
    template<class OP>
    constexpr bool Executor::CPU(uint64_t begin, uint64_t end, OP operation) noexcept
    {
        if (end < begin || end > std::numeric_limits<size_t>::max()) return false;
        try 
        {
            for (size_t i = begin; i < end; i++) 
            {
                operation(i);
            }
            return true;
        }
        catch(...)
        {
            return false;
        }
    }    

    template<class OP>
    constexpr bool Executor::Run(
        Device& device,
        CDV::ComputerBackend backend,
        uint64_t count,
        OP operation
    ) noexcept
    {
    #if !defined (SN_ACPP_ENABLED)
        (void) device;
        if (backend == CDV::ComputerBackend::CPU || backend == CDV::ComputerBackend::AUTOMATIC) 
        {
            return CPU(0u, count, operation);
        }
        return false;
    #else
        switch (backend) 
        {
            case CDV::ComputerBackend::CPU:
                return CPU( 0u, count, operation );
            case CDV::ComputerBackend::GPU:
            case CDV::ComputerBackend::AUTOMATIC:
                return GPU(device, UNSIGNED_ZERO, count, operation);
        }
        return false;
    #endif
    }

#if defined (SN_ACPP_ENABLED)
    template<class OP>
    sycl::event Executor::Submit(
        sycl::queue& queue,
        uint64_t begin,
        uint64_t end,
        OP operation,
        std::span<const sycl::event> dependecies
    )
    {
        static_assert(std::is_trivially_copyable_v<OP>, "Device operation must be trivally copyable");
        if (end <= begin || end > std::numeric_limits<size_t>::max()) 
        {
            throw std::invalid_argument("Invalid device execution range");
        }

        return queue.submit([&](sycl::handler& command){
            for (const sycl::event& dependecy : dependecies) command.depends_on(dependecy);
            command.parallel_for(
                sycl::range<1>{static_cast<size_t>(end - begin)}, 
                [=](sycl::id<1> i)
                {
                    operation(begin + static_cast<uint64_t>(i[0]));
                }
            );
        });
    }

    template<class OP>
    std::optional<sycl::event> Executor::SubmitGPU(
        Device& device,
        uint64_t begin,
        uint64_t end,
        OP operation,
        std::span<const sycl::event> dependecies
    ) noexcept
    {
        static_assert(std::is_trivially_copyable_v<OP>, "Not Trivially Copyable");
        if (
            !device.NumericReady() ||
            end <= begin
        ) 
        {
            return std::nullopt;
        }

        try 
        {
            return Submit(*device.ComputeQueuePtr(), begin, end, operation, dependecies);
        }
        catch (...)
        {
            device.MarkField();
            return std::nullopt;
        }
    }

    template<class OP>
    constexpr bool Executor::GPU(
        Device& device,
        uint64_t begin,
        uint64_t end,
        OP operation
    ) noexcept
    {
        static_assert(std::is_trivially_copyable_v<OP>, "Device operation must be trivially copyable.");
        if (end <= begin) 
        {
            return end == begin;
        }

        sycl::queue* queue = device.ComputeQueuePtr();
        if (!queue) return false;
        try 
        {
            const uint64_t count = end - begin;
            queue->parallel_for(
                sycl::range<1>{count}, 
                [=](sycl::id<1> id)
                {
                    operation(begin + static_cast<size_t>(id[0]));
                }
            );
            return device.Synchronize();
        }
        catch(...)
        {
            (void)device.Synchronize();
            return false;
        }
    }
#endif
}

namespace BidirectionalInMemGraph::ComputerDetail
{
    template<class DT, class Transform>
    constexpr bool Reduction::CPU(
        uint64_t count,
        Transform transform,
        DT& result
    ) noexcept
    {
        try
        {
            DT sum{};
            for (uint64_t i = 0; i < count; i++)
            {
                sum += transform(i);
            }

            result = sum;
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

#if defined (SN_ACPP_ENABLED)
    template<class DT, class Transform, class Combine>
    sycl::event Reduction::Submit(
        sycl::queue queue,
        uint64_t count,
        Transform transform,
        DT* result,
        DT identity,
        Combine combine
    )
    {
        static_assert(ScalarValueConcept<DT>, "Unsupported reduction dtype.");
        static_assert(std::is_trivially_copyable_v<Transform>, "Reduction transform must be trivially copyable.");
        if (!count || count > std::numeric_limits<size_t>::max() || !result ||
            sycl::get_pointer_type(result, queue.get_context()) == sycl::usm::alloc::unknown) 
        {
            throw std::invalid_argument("Ivalid device reduction range or destination");
        }
        return queue.submit([=](sycl::handler& command){
            auto reduction = sycl::reduction(
                result, identity, combine,
                sycl::property_list{sycl::property::reduction::initialize_to_identity{}}
            );
            command.parallel_for(
                sycl::range<1>{static_cast<size_t>(count)},
                reduction,
                [=](sycl::id<1> i, auto& value)
                {
                    value.combine(transform(static_cast<uint64_t>(i[0])));
                }
            );
        });
    }

    template<class DT, class Transform, class Combine>
    constexpr bool Reduction::GPU(
        Device& device,
        uint64_t count,
        Transform transform,
        DT& result,
        DT identity,
        Combine combo
    ) noexcept
    {
        static_assert(ScalarValueConcept<DT>, "unsupported dtype");
        static_assert(std::is_trivially_copyable_v<Transform>, "Transform not tgrivially copyable");

        sycl::queue* queue = device.ComputeQueuePtr();
        if (!queue) return false;
        DT* scratch = nullptr;
        DT completed{};
        try 
        {
            scratch = sycl::malloc_device<DT>(1u, *queue);
            if (!scratch) return false;
            Submit(*queue, count, transform, scratch, identity, combo);
            queue->memcpy(&completed, scratch, sizeof(DT));
            const bool ok = device.SyncComputeQ();
            sycl::free(std::exchange(scratch, nullptr), *queue);
            if (ok) result = completed;
            return ok;
        }
        catch (...)
        {
            (void)device.SyncComputeQ();
            if (scratch) 
            {
                try 
                {
                    sycl::free(scratch, *queue);
                }
                catch (...)
                {
                }
            }
            return false;
        }
    }

    template<class Pradicate>
    bool Reduction::AllOfGPU(
        Device& device,
        uint64_t count,
        Pradicate predicate,
        bool& result
    ) noexcept
    {
        int all = 1;
        const bool ok = GPU<int>(
            device,
            count,
            [=](uint64_t i) noexcept
            {
                return static_cast<bool>(predicate(i)) ? 1 : 0;
            },
            all,
            1,
            sycl::minimum<int>{}
        );
        if (ok) result = (all != UNSIGNED_ZERO);
        return ok;
    }
#endif
}