#pragma once
#include "Components/CkpRegion.hpp"

#include "oneMath/Dense/TensorArithmetic.hpp"
#include "oneMath/GHGF/GhgfMath.hpp"

namespace BidirectionalInMemGraph 
{
    class Computer
    {
        ComputerDetail::SessionCompute Session_{};
        ComputerDetail::RegionCompute Region_{Session_};
        ComputerDetail::CheckpointCompute Checkpoint_{Session_};

    public:
        Computer() noexcept = default;
        Computer(const Computer&) = delete;
        Computer& operator = (const Computer&) = delete;

        ComputerDetail::SessionCompute& Session() noexcept {return Session_;}
        const ComputerDetail::SessionCompute& Session() const noexcept {return Session_;}
        ComputerDetail::RegionCompute& Region() noexcept {return Region_;}
        ComputerDetail::CheckpointCompute& Checkpoint() noexcept {return Checkpoint_;}
    };
}
