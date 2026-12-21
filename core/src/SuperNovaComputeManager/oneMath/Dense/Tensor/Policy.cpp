// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../Policy.hpp"

namespace BidirectionalInMemGraph::ComputerDetail 
{

    std::optional<std::string> DenseExecutionPolicy::Environment_(const char* key)
    {
    #if defined (_MSC_VER)
        char* buffer = nullptr;
        const auto result = ::_dupenv_s(&buffer, nullptr, key);
        const std::unique_ptr<char, decltype(&std::free)>value(buffer, &std::free);
        if (result == 0 && value) return std::string(value.get());
    #else
        if (const char* value = std::getenv(key)) return value;
    #endif
    
        return std::nullopt;
    }

    std::optional<bool> DenseExecutionPolicy::Switch_(const char* key)
    {
        const std::optional<std::string> value = Environment_(key);
        if (!value) return std::nullopt;
        if (*value == PolicyValuesD::Disabled) return false;
        if (*value == PolicyValuesD::Enabled) return true;

        throw std::invalid_argument(std::string(key) + " must be 0 or 1");
    }

    DenseExecutionPolicy DenseExecutionPolicy::FromEnvironment()
    {
        const std::string gemm = Environment_(KeysOfDensePolicy::GemmStrategy).value_or(PolicyValuesD::Auto);
        const std::string rnn = Environment_(KeysOfDensePolicy::RecurrentStrategy).value_or(PolicyValuesD::Auto);
        GemmStrategyD gemm_stratgy = GemmStrategyD::Auto;
        RecurrentStratagyD recurrent = RecurrentStratagyD::Auto;
        if (gemm == PolicyValuesD::Direct) gemm_stratgy = GemmStrategyD::Direct;
        else if (gemm == PolicyValuesD::Packed) gemm_stratgy = GemmStrategyD::Packed;
        else if ( gemm != PolicyValuesD::Auto)
        {
            throw std::invalid_argument(std::string(KeysOfDensePolicy::GemmStrategy) + "must be auto, direct or packed");
        }

        if (rnn == PolicyValuesD::Disabled || rnn == PolicyValuesD::Queue)
        {
            recurrent = RecurrentStratagyD::Queue;
        }
        else if (rnn == PolicyValuesD::Enabled || rnn == PolicyValuesD::Temporal)
        {
            recurrent = RecurrentStratagyD::Temporal;
        }
        else if (rnn == PolicyValuesD::Tiled)
        {
            recurrent = RecurrentStratagyD::Tiled;
        }
        else if (rnn != PolicyValuesD::Auto)
        {
            throw std::invalid_argument(std::string(KeysOfDensePolicy::RecurrentStrategy) + " must be auto , queue or tiled");
        }

        DenseExecutionPolicy policy{};
        policy.Gemm_ = gemm_stratgy;
        policy.Recurrent_ = recurrent;
        policy.GroupUpdates_ = Switch_(KeysOfDensePolicy::GroupUpdates);
        policy.GroupPacks_ = Switch_(KeysOfDensePolicy::GroupPacks);
        policy.EventTail_ = Switch_(KeysOfDensePolicy::EventTail);
        policy.PrefixHistory_ = Switch_(KeysOfDensePolicy::PrefixHistory);
        return policy;
    }

    bool DenseExecutionPolicy::Pack(size_t rows, size_t columns, size_t batch, InstantProfiller ip, size_t tiles) const noexcept
    {
        if (Gemm_ == GemmStrategyD::Packed) return true;
        if (Gemm_ == GemmStrategyD::Auto && ip.CudaProfile() && tiles >= 2 &&
            batch >= PolicyThresholdsD::PackMinBatch && batch <= PolicyThresholdsD::PackMaxBatch && 
            columns && rows <= PolicyThresholdsD::PackedBytesLimit / sizeof(float) / columns) return true;
        if (Gemm_ == GemmStrategyD::Auto && ip.Cpu && tiles >= 4) //?? why 4??
        {
            // Limit the CPU extension to fragmented matrices of at most 1 Mi elements.
            // The layout also enforces its aggregate packing budget.
            constexpr size_t MAX_CPU_PACK_ELEMENTS = 1024 * 1024;
            if (batch >= 8 && batch <= PolicyThresholdsD::PackMaxBatch && columns && // Why batch >= 8
                rows <= MAX_CPU_PACK_ELEMENTS / columns) return true;
        }
        return Gemm_ == GemmStrategyD::Auto &&
            (ip.Cpu || ip.CudaProfile()) &&
            batch >= PolicyThresholdsD::PackMinBatch &&
            batch <= PolicyThresholdsD::PackMaxBatch &&
            rows <= PolicyThresholdsD::PackMaxRows &&
            columns <= PolicyThresholdsD::PackMaxColumns;
    }

    bool DenseExecutionPolicy::UsePrefix(
        size_t steps,
        size_t batch,
        size_t width,
        const InstantProfiller& ip) const noexcept
    {
        return
            steps >= PolicyThresholdsD::PrefixMinSteps &&
            PrefixHistory_.value_or((ip.Cpu || ip.CudaProfile()) &&
                steps <= PolicyThresholdsD::PrefixMaxSteps &&
                batch <= PolicyThresholdsD::PrefixMaxBatch &&
                width <= PolicyThresholdsD::PrefixMaxWidth
            );
    }
}