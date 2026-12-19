// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Execution.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training
{
    // Parameter coordinates are identified by family, layer and position within the full matrix. 
    // A region binding owns the corresponding generation pin.
    struct RecurrentParameterRegion final 
    {
        std::string Name;
        size_t Layer{}, Rows{}, Columns{};
    };

    class RecurrentStorage final
    {
        std::shared_ptr<APCFinilizer> Fabric_;
    };
}