// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "Providers.cpp"

namespace BidirectionalInMemGraph::GMI::Dense
{
    size_t RecurrentShape::ParameterCount() const
    {
        Require(Layers && Layers - 1 <= (SIZE_MAX - FIRST_LP) / EXTRA_LP, "Invalid recurrent layer count.");
        return FIRST_LP + (Layers -1) * EXTRA_LP;
    }
}