#include <SuperNova>

#include "State.hpp"

namespace BidirectionalInMemGraph::ComputerDetail
{
    DenseTensor DenseTensor::Transpose() const
    {
        DenseTensor next = *this;
        std::swap(next.Rows, next.Columns);
        std::swap(next.RowStride, next.ColumnStride);
        return next;
    }

    DenseTensor DenseTensor::Slice(bool rows, int64_t start, int64_t count) const
    {
        ValidateStorage(*this);
        const int64_t size = rows ? Rows : Columns;
        if (start < UNSIGNED_ZERO || count <= UNSIGNED_ZERO ||  start > size ||
            count > (size - start)) 
        {
            throw std::invalid_argument("Invalid dense tensor slice");
        }
        const size_t offset = static_cast<size_t>(start) * (rows ? RowStride : ColumnStride);
        if (offset >= ExtentOfTensor) throw std::invalid_argument(
            "Dense tensor slice exceeds storage"
        );
        DenseTensor next = *this;
        next.Data += offset;
        if (next.Writable_) next.Writable_ += offset;
        next.ExtentOfTensor -= offset;
        (rows ? next.Rows : next.Columns) = count;
        return next;
    }

    DenseTensor DenseTensor::Flat() const
    {
        if (ColumnStride != 1 || (Rows > 1 && RowStride != Columns)) 
        {
            throw std::invalid_argument("Dense flatten requires contigious storage.");
        }
        ValidateStorage(*this);
        const int64_t count = static_cast<int64_t>(Elements(Rows, Columns));
        DenseTensor next = * this;
        next.Rows = 1;
        next.Columns = next.RowStride = count;
        return next;
    }

}