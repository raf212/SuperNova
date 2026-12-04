#pragma once
#include "ComputerRuntime.hpp"

namespace BidirectionalInMemGraph::ComputerDetail
{

#if defined (SN_ACPP_ENABLED)
    template<class DT>
    class StagedRange final
    {
    private:
        using NumericRange = CDV::NumericRange<DT>;
        using U = std::remove_cv_t<DT>;

        Device& Device_;
        NumericRange Range_;
        U* Local_{nullptr};
    public:
        StagedRange(Device& device, NumericRange range) noexcept :
            Device_(device), Range_(range)
        {}
        StagedRange(const StagedRange&) = delete;
        StagedRange& operator = (const StagedRange&) = delete;
        StagedRange(StagedRange&& other) noexcept :
            Device_(other.Device_), Range_(other.Range_), Local_(std::exchange(other.Local_, nullptr))
        {}
        ~StagedRange() noexcept
        {
            if (!Local_) return;
            if (!Device_.Drain()) std::terminate();
            try 
            {
                sycl::free(Local_, *Device_.ComputeQueuePtr());
            }
            catch (...)
            {

            }
        }

        bool PrepareStage();

        DT* Data() const noexcept {return Local_;}

        bool Download();
    };
#endif

    struct Executor final
    {
        template<class OP>
        static constexpr bool CPU(uint64_t begin, uint64_t end, OP operation) noexcept;
        
        template<class OP>
        static constexpr bool Run(
            Device& device,
            CDV::ComputerBackend backend,
            uint64_t count,
            OP operation
        ) noexcept;
    #if defined (SN_ACPP_ENABLED)
        template<class OP>
        static sycl::event Submit(
            sycl::queue& queue,
            uint64_t begin,
            uint64_t end,
            OP operation,
            std::span<const sycl::event> dependecies = {}
        );

        template<class OP>
        static std::optional<sycl::event> SubmitGPU(
            Device& device,
            uint64_t begin,
            uint64_t end,
            OP operation,
            std::span<const sycl::event> dependecies = {}
        ) noexcept;

        template<class OP>
        static constexpr bool GPU(
            Device& device,
            uint64_t begin,
            uint64_t end,
            OP operation
        ) noexcept;
    #endif
    };

    struct Reduction final
    {
        template<class DT, class Transform>
        static constexpr bool CPU(
            uint64_t count,
            Transform transform,
            DT& result
        ) noexcept;

    #if defined (SN_ACPP_ENABLED)
        template<class DT, class Transform, class Combine = sycl::plus<DT>>
        static sycl::event Submit(
            sycl::queue queue,
            uint64_t count,
            Transform transform,
            DT* result,
            DT identity = {},
            Combine combine = {}
        );

        template<class DT, class Transform, class Combine = sycl::plus<DT>>
        static constexpr bool GPU(
            Device& device,
            uint64_t count,
            Transform transform,
            DT& result,
            DT identity = {},
            Combine combo = {}
        ) noexcept;

        template<class Pradicate>
        static bool AllOfGPU(
            Device& device,
            uint64_t count,
            Pradicate predicate,
            bool& result
        ) noexcept;
    #endif
    };
}

#include "../../../templates/SuperNovaComputeManager/Runtime/CpRuntimeManager.tpp"
