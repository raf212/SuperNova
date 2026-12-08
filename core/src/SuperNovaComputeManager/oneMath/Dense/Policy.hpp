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
        static constexpr std::string_view Auto = "auto";

        // GEMM strategies
        static constexpr std::string_view Direct = "direct";
        static constexpr std::string_view Packed = "packed";

        // Recurrent strategies
        static constexpr std::string_view Queue = "queue";
        static constexpr std::string_view Temporal = "temporal";
        static constexpr std::string_view Tiled = "tiled";

        // Feature overrides
        static constexpr std::string_view Disabled = "0";
        static constexpr std::string_view Enabled = "1";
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
    private:
        GemmStrategyD Gemm_;
        RecurrentStratagyD Recurrent_;
        std::optional<bool> GroupUpdates_, GroupPacks_, EventTail_, PrefixHistory_;

        static constexpr std::optional<std::string_view> Environment_(const char* key)
        {
            if (const char* value = std::getenv(key)) return value;
            return std::nullopt;
        }

        static constexpr std::optional<bool> Switch(const char* key);
    public:
        static constexpr size_t PACKED_BYTES_LIMITS = 64 * 1024 * 1024;

        static constexpr DenseExecutionPolicy FromEnvironment()
        {
            const std::string_view gemm = Environment_(KeysOfDensePolicy::GemmStrategy).value_or(PolicyValuesD::Auto);
            const std::string_view rnn = Environment_(KeysOfDensePolicy::RecurrentStrategy).value_or(PolicyValuesD::Auto);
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
            policy.GroupUpdates_ = Switch(KeysOfDensePolicy::GroupUpdates);
            policy.GroupPacks_ = Switch(KeysOfDensePolicy::GroupPacks);
            policy.EventTail_ = Switch(KeysOfDensePolicy::EventTail);
            policy.PrefixHistory_ = Switch(KeysOfDensePolicy::EventTail);
            return policy;
        }

    };
}