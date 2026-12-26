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
        template<class> friend class BasicSyncDenseTensor;
    private:
        GemmStrategyD Gemm_ = GemmStrategyD::Auto;
        RecurrentStratagyD Recurrent_ = RecurrentStratagyD::Auto;
        std::optional<bool> GroupUpdates_, GroupPacks_, EventTail_, PrefixHistory_;

        static std::optional<std::string> Environment_(const char* key);
        static std::optional<bool> Switch_(const char* key);

    public:

        static DenseExecutionPolicy FromEnvironment();

        bool Pack(size_t rows, size_t columns, size_t batch, InstantProfiller ip, size_t tiles = 0) const noexcept;

        bool UsePrefix(
            size_t steps,
            size_t batch,
            size_t width,
            const InstantProfiller& ip) const noexcept;

        constexpr RecurrentStratagyD Recurrent() const noexcept {return Recurrent_;}

        constexpr bool GroupPacks(const InstantProfiller& profile) const noexcept
        {
            return GroupPacks_.value_or(profile.CudaProfile());
        }

        constexpr bool EventTail() const noexcept {return EventTail_.value_or(false);}
        
    };
}