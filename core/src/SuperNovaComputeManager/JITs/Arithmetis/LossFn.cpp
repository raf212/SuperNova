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

    DenseTensor ArithmetiOfDT::CrossEntropy(const DenseTensor &logits, const DenseTensor &labels)
    {
        CheckLabelGeometry(logits, labels);
        const KarnelView<const float> values = Memory_.State_->View(logits);
        const KarnelView<const float> indicies = Memory_.State_->View(labels);
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        DenseTensor out = Memory_.Empty(1, 1);
        float* result = out.WriteData();
        const auto RowLoss___ = [=](size_t row)
        {
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indicies[row], columns);
            if (label == columns) return std::numeric_limits<float>::quiet_NaN();
            const CrossEntropyRow<float> normalizer = NormalizeLogits(values, offset, columns, label);
            return normalizer.Loss(values[offset + label]) / static_cast<float>(rows);
        };
        Memory_.State_->CountUp.Reduction();
        if (Memory_.State_->Gpu()) Memory_.State_->Submitted(Reduction::Submit(
            Memory_.ComputeQueue(), rows, RowLoss___, result));
        else if (!Reduction::CPU(rows, RowLoss___, *result)) throw std::runtime_error(
            "Cross-entropy reduction failed");
        return out;
    }

    std::pair<DenseTensor, DenseTensor> ArithmetiOfDT::CrossEntropyWithGradient(const DenseTensor &logits, const DenseTensor &labels)
    {
        CheckLabelGeometry(logits, labels);
        const KarnelView<const float> values = Memory_.State_->View(logits);
        const KarnelView<const float> indices = Memory_.State_->View(labels);
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        const float scale = 1.0f / static_cast<float>(rows);
        DenseTensor loss = Memory_.Empty(1, 1);
        DenseTensor derivative = Memory_.Empty(logits.Rows(), logits.Columns());
        const KarnelView<float> gradient = Memory_.State_->WriteView(derivative);
        
        const auto RowLoss___ = [=] (size_t row)
        {
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indices[row], columns);
            const CrossEntropyRow<float> normalize = NormalizeLogits(values, offset, columns, label);
            WriteCrossEntropyGradient(gradient, offset, columns, label, normalize, scale);
            return label == columns ? std::numeric_limits<float>::quiet_NaN() : (normalize.Loss(values[offset + label]) * scale);
        };
        float* result = loss.WriteData();
        Memory_.State_->CountUp.Reduction();
        if (Memory_.State_->Gpu()) Memory_.State_->Submitted(
            Reduction::Submit(Memory_.ComputeQueue(), rows, RowLoss___, result));
        else if (!Reduction::CPU(rows, RowLoss___, *result)) throw std::runtime_error("Cross-entropy reduction failed");
        return {std::move(loss), std::move(derivative)};
    }

    DenseTensor ArithmetiOfDT::CrossEntropyBackward(const DenseTensor &logits, const DenseTensor &labels)
    {
        return CrossEntropyDerivative_(nullptr, logits, labels);
    }

    DenseTensor ArithmetiOfDT::CrossEntropyBackward(const DenseTensor &seed, const DenseTensor &logits, const DenseTensor &label)
    {
        return CrossEntropyDerivative_(&seed, logits, label);
    }

    DenseTensor ArithmetiOfDT::CrossEntropyDerivative_(const DenseTensor *seed, const DenseTensor &logits, const DenseTensor &lables)
    {
        CheckLabelGeometry(logits, lables);
        if (seed && (seed->Rows() != 1 || seed->Columns() != 1)) 
            throw std::invalid_argument("Cross-entropy requirs a scalar gradient seed.");
        const KarnelView<const float> values = Memory_.State_->View(logits);
        const KarnelView<const float> indices = Memory_.State_->View(lables);
        const KarnelView<const float> gain = seed ? Memory_.State_->View(*seed) : KarnelView<const float>{};
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        DenseTensor out = Memory_.Empty(logits.Rows(), logits.Columns());
        const KarnelView<float> gradient = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(rows, [=](size_t row){
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indices[row], columns);
            const CrossEntropyRow<float> normalizer = NormalizeLogits(values, offset, columns, label);
            const float scale = (gain.Data ? gain[0] : 1.0f)  / static_cast<float>(rows);
            WriteCrossEntropyGradient(gradient, offset, columns, label, normalizer, scale);
        });
        return out;
    }

    DenseTensor ArithmetiOfDT::MSE(const DenseTensor &input, const DenseTensor &target)
    {
        RequireSameShape(input, target);
        const KarnelView a = Memory_.State_->View(input);
        const KarnelView b = Memory_.State_->View(target);
        DenseTensor out = Memory_.Empty(1, 1);
        const size_t count = Elements(input.Rows(), input.Columns());
        const auto SquaredError___ = [=](size_t i){
            const float delta = a[i] - b[i];
            return delta * delta;
        };
        float* dst = out.WriteData();
        const float divisor = static_cast<float>(count);
        Memory_.State_->CountUp.Reduction();
        if (OneMathInfo::IsGPU(out.Device())) 
        {
            sycl::queue& queue = Memory_.ComputeQueue();
            Memory_.State_->Submitted(Reduction::Submit(queue, count, SquaredError___, dst));
            Memory_.State_->Submitted(queue.single_task([=]{
                *dst /= divisor;
            }));
        }
        else 
        {
            if (!Reduction::CPU(count, SquaredError___, *dst))
            {
                throw std::runtime_error("Dense host reduction failed");
            }
            *dst /= divisor;
        }
        return out;
    }

    DenseTensor ArithmetiOfDT::MSEBackward(const DenseTensor &seed, const DenseTensor &input, const DenseTensor &target)
    {
        return MSEDerivative_(&seed, input, target);
    }

    DenseTensor ArithmetiOfDT::MSEDerivative_(const DenseTensor* seed, const DenseTensor& input, const DenseTensor& target)
    {
        RequireSameShape(input, target);
        if (seed && (seed->Rows() != 1 || seed->Columns() != 1))
        {
            throw std::invalid_argument("Dense MSE requires a scalar gradiant seed.");
        }
        const KarnelView a = Memory_.State_->View(input);
        const KarnelView b = Memory_.State_->View(target);
        const auto gain = seed ? Memory_.State_->View(*seed) : KarnelView<const float>{};
        DenseTensor out = Memory_.Empty(input.Rows(), input.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out);
        const size_t count = Elements(input.Rows(), input.Columns());
        const float scale = (2.0f / static_cast<float>(count));
        Memory_.State_->ForEach(count, [=](size_t i){
            dst[i] = (a[i] - b[i]) * ((gain.Data ? gain[0] : 1.0f) * scale);
        });
        return out;
    }

    DenseTensor ArithmetiOfDT::MSEBackward(const DenseTensor& input, const DenseTensor& target)
    {
        return MSEDerivative_(nullptr, input, target);
    }
}
#endif