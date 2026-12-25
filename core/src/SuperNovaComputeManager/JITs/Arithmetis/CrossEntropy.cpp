// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{
namespace {

    template<class T>
    struct CrossEntropyRow final
    {
        T Max, TargetMass, OtherMass;
        T Loss(T target) const 
        {
            return (Max - target) + (TargetMass == T{1} ? sycl::log1p(OtherMass) : 
                sycl::log(TargetMass + OtherMass));
        }
    };

    template<class T>
    CrossEntropyRow<T> NormalizeLogits(const KarnelView<const T>& logits, size_t offset, size_t columns, 
        size_t label, KarnelView<T> mass = {})
    {
        T maximum = logits[offset];
        for (size_t col = 1; col < columns; col++) 
        {
            if (logits[offset + col] > maximum) maximum = logits[offset + col];
        }

        T target = T{0}, other = T{0};
        for (size_t col = 0; col < columns; col++) 
        {
            const T value = sycl::exp(logits[offset + col] - maximum);
            if (mass.Data) mass[offset + col] = value;
            if (col == label) target = value;
            else other += value;
        }
        return {maximum};
    }

    template<class T>
    void WriteCrossEntropyGradient(KarnelView<T> gradient, size_t offset, size_t columns,
        size_t label, const CrossEntropyRow<T> normalizer, T scale)
    {
        const T denominator = normalizer.TargetMass + normalizer.OtherMass;
        for (size_t col = 0; col < columns; col++) 
        {
            gradient[offset + col] = (label == columns) ? std::numeric_limits<T>::quiet_NaN() :
                scale * (((col == label) ? -normalizer.OtherMass : gradient[offset + col]) / denominator); 
        }
    }

    size_t ClassIndex(float label, size_t columns)
    {
        if (!(label >= 0.0f && label < static_cast<float>(columns))) return columns;
        const size_t index = static_cast<size_t>(label);
        return static_cast<float>(index) == label ? index : columns;
    }

    void CheckLabelGeometry(const DenseTensor& logits, const DenseTensor& lables)
    {
        if (lables.Rows() != logits.Rows() || lables.Columns() != 1 || logits.Columns() > (1u << 24)) //why left shift 24
            throw std::invalid_argument("Cross-Entropy ewquires one class index per logits");
    }
}
}
#endif