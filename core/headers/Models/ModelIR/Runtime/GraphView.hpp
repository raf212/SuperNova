// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../../../SuperNovaComputeManager/Computer.hpp"

namespace BidirectionalInMemGraph::GMI 
{
    class ModelViewGraph final 
    {
        APCFinilizer& Fabric_;
        GMI::ModelId Model_;

    public:
        ModelViewGraph(APCFinilizer& fabric, ModelId model) noexcept :
            Fabric_(fabric), Model_(model)
        {}

        ModelAPC* Assignment(uint32_t slot) const noexcept
        {
            return Fabric_.AssignedModel_(slot) == Model_ ? Fabric_.ModelAPC_(slot) : nullptr;
        }
    };
}