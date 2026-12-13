// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <SuperNova>

namespace BidirectionalInMemGraph::ComputerDetail 
{
    enum class GemmStrategyD : uint8_t
    {
        Auto = 0,
        Direct = 1,
        Packed = 2
    };

    enum class RecurrentStratagyD
    {
        Auto = 0,
        Queue = 1,
        Temporal = 2,
        Tiled = 3
    };

    struct KeysOfDensePolicy final
    {
        static constexpr char GemmStrategy[] = "SN_DENSE_GEMM_STRATEGY";
        static constexpr char RecurrentStrategy[] = "SN_RNN_TEMPORAL";
        static constexpr char GroupUpdates[] = "SN_DENSE_GROUP_UPDATES";
        static constexpr char GroupPacks[] = "SN_DENSE_GROUP_PACKS";
        static constexpr char EventTail[] = "SN_DENSE_EVENT_TAIL";
        static constexpr char PrefixHistory[] = "SN_RNN_PREFIX_HISTORY";
    };

    struct PolicyValuesD final
    {
        static constexpr std::string Auto = "auto";

        // GEMM strategies
        static constexpr std::string Direct = "direct";
        static constexpr std::string Packed = "packed";

        // Recurrent strategies
        static constexpr std::string Queue = "queue";
        static constexpr std::string Temporal = "temporal";
        static constexpr std::string Tiled = "tiled";

        // Feature overrides
        static constexpr std::string Disabled = "0";
        static constexpr std::string Enabled = "1";
    };

    struct PolicyThresholdsD final
    {
        // Fragmented GEMM packing
        static constexpr size_t PackMinBatch = 16;
        static constexpr size_t PackMaxBatch = 128;
        static constexpr size_t PackMaxRows = 784;
        static constexpr size_t PackMaxColumns = 784;
        static constexpr size_t PackedBytesLimit = 64 * 1024 * 1024;

        // Recurrent prefix history
        static constexpr size_t PrefixMinSteps = 2;
        static constexpr size_t PrefixMaxSteps = 28;
        static constexpr size_t PrefixMaxBatch = 128;
        static constexpr size_t PrefixMaxWidth = 128;
    };

    struct DenseExecutionPolicy
    {
        friend class SyncDenseTensor;
    private:
        GemmStrategyD Gemm_ = GemmStrategyD::Auto;
        RecurrentStratagyD Recurrent_ = RecurrentStratagyD::Auto;
        std::optional<bool> GroupUpdates_, GroupPacks_, EventTail_, PrefixHistory_;

        static std::optional<std::string> Environment_(const char* key)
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

        static std::optional<bool> Switch_(const char* key)
        {
            const std::optional<std::string> value = Environment_(key);
            if (!value) return std::nullopt;
            if (*value == PolicyValuesD::Disabled) return false;
            if (*value == PolicyValuesD::Enabled) return true;

            throw std::invalid_argument(std::string(key) + " must be 0 or 1");
        }

    public:

        static DenseExecutionPolicy FromEnvironment()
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

        constexpr bool Pack(size_t rows, size_t columns, size_t batch, InstantProfiller ip) const noexcept
        {
            if (Gemm_ == GemmStrategyD::Packed) return true;
            return Gemm_ == GemmStrategyD::Auto &&
                (ip.Cpu || ip.CudaProfile()) &&
                batch >= PolicyThresholdsD::PackMinBatch &&
                batch <= PolicyThresholdsD::PackMaxBatch &&
                rows <= PolicyThresholdsD::PackMaxRows &&
                columns <= PolicyThresholdsD::PackMaxColumns;
        }

        constexpr bool UsePrefix(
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

    };
}