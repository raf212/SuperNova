// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../../../SuperNovaComputeManager/oneMath/Dense/Policy.hpp"
#include "../../Optimizer.hpp"
#include "../../IndexedProjection.hpp"
#include "../../RecurrentStorage.hpp"

namespace BidirectionalInMemGraph::GMI::Dense 
{
namespace {
    using Training::Elements;
    using Training::Require;
    using ComputerDetail::DenseMathBackend;
    using MatrixShape = std::pair<size_t, size_t>;
    using Shape = std::vector<MatrixShape>;

    constexpr size_t FIRST_LP = static_cast<size_t>(RecurrentPapameter::Count);
    constexpr size_t EXTRA_LP = 4;

    constexpr size_t Index(RecurrentPapameter id) {return static_cast<size_t>(id);}
    constexpr size_t WY = Index(RecurrentPapameter::OutputWeight);
    constexpr size_t BY = Index(RecurrentPapameter::OutputBias);
}
}