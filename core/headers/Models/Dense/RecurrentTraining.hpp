// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "DenseTraining.hpp"

namespace BidirectionalInMemGraph::GMI::Dense 
{
    using ComputerDetail::DenseActivation;

    enum class RecurrentPapameter : uint8_t
    {
        InputWeight = 0,
        RecurrentWeight = 1,
        HiddenBias = 2,
        OutputWeight = 3,
        OutputBias = 4,
        RecurrentBias = 5,
        Count = 6
    };

    template<class T>
    using RecurrentValues = std::vector<std::vector<T>>;

    static constexpr std::optional<DenseActivation> RecurrentActivation(DenseActivation da) noexcept
    {
        return da == DenseActivation::Identity ? std::nullopt : std::optional(da);
    }

    struct RecurrentOptions final
    {
        DenseActivation Activation{DenseActivation::Tanh};
        bool CrossEntropy{};
        bool FirstStepLoss{};
        bool operator == (const RecurrentOptions&) const
        {
            return RecurrentActivation(Activation).has_value();
        }
    };

    struct RecurrentShape final 
    {
        size_t InputWidth, HiddenCapacity{}, OutputWidth{};
        RecurrentOptions Options{};
        size_t Layers{};
        size_t ParameterCount() const;
        bool operator == (const RecurrentShape&) const = default;
    };

    template<class T>
    struct RecurrentCheckpoint_t final
    {
        struct PendingEdit final
        {
            std::vector<size_t> Active;
            uint64_t Target{}, Deadline{};
        };

        static constexpr uint32_t FORMAT_VERSION = 1;
        uint32_t Version{FORMAT_VERSION};
        RecurrentShape Shape;
        uint64_t Revision{}, Update{};
        std::vector<size_t> Active;
        RecurrentValues<T> Parameters;
        std::vector<MomentImageDense<T>> Moments;
        std::optional<PendingEdit> Pending;
        size_t StateRows{};
        std::vector<T> Hidden;
    };
    using RecurrentCheckpointF32 = RecurrentCheckpoint_t<float>;

    template<class T>
    struct RecurrentResult_t final
    {

    };

}