#pragma once
#include "../Components/CkpRegion.hpp"

#if defined (SN_ONEMATH_ENABLED)
    #include "GemmMath.hpp"
#endif

namespace BidirectionalInMemGraph::ComputerDetail 
{
    enum class DenseMathBackend : uint8_t
    {
        OneMathCPU = 0,
        OneMathGPU = 1
    };

    struct DenseTensor final
    {
        float* Data{};
        int64_t Rows{}, Columns{}, RowStride{}, ColumnStride{};
        size_t ExtentOfTensor{};
        std::shared_ptr<void> Lease{};
        bool Device{};

        DenseTensor Transpose() const;
        DenseTensor Slice(bool rows, int64_t start, int64_t count) const;
    };
}