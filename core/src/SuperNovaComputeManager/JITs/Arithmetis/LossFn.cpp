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
        return {maximum, target, other};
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

    template<class Scalar>
    size_t ClassIndex(Scalar label, size_t columns)
    {
        if (!(label >= Scalar{0} && label < static_cast<Scalar>(columns))) return columns;
        const size_t index = static_cast<size_t>(label);
        return static_cast<Scalar>(index) == label ? index : columns;
    }

    template<class Scalar>
    void CheckLabelGeometry(const BasicDenseTensor<Scalar>& logits, const BasicDenseTensor<Scalar>& lables)
    {
        if (lables.Rows() != logits.Rows() || lables.Columns() != 1 || logits.Columns() > (int64_t{1} << std::numeric_limits<Scalar>::digits))
            throw std::invalid_argument("Cross-Entropy ewquires one class index per logits");
    }
}

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::CrossEntropy(const BasicDenseTensor<Scalar> &logits, const BasicDenseTensor<Scalar> &labels)
    {
        CheckLabelGeometry(logits, labels);
        const KarnelView<const Scalar> values = Memory_.State_->View(logits);
        const KarnelView<const Scalar> indicies = Memory_.State_->View(labels);
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        BasicDenseTensor<Scalar> out = Memory_.Empty(1, 1);
        Scalar* result = out.WriteData();
        const auto RowLoss___ = [=](size_t row)
        {
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indicies[row], columns);
            if (label == columns) return std::numeric_limits<Scalar>::quiet_NaN();
            const CrossEntropyRow<Scalar> normalizer = NormalizeLogits(values, offset, columns, label);
            return normalizer.Loss(values[offset + label]) / static_cast<Scalar>(rows);
        };
        Memory_.State_->CountUp.Reduction();
        if (Memory_.State_->Gpu()) Memory_.State_->Submitted(Reduction::Submit(
            Memory_.ComputeQueue(), rows, RowLoss___, result));
        else if (!Reduction::CPU(rows, RowLoss___, *result)) throw std::runtime_error(
            "Cross-entropy reduction failed");
        return out;
    }

    template<class Scalar>
    std::pair<BasicDenseTensor<Scalar>, BasicDenseTensor<Scalar>> BasicArithmetiOfDT<Scalar>::CrossEntropyWithGradient(const BasicDenseTensor<Scalar> &logits, const BasicDenseTensor<Scalar> &labels)
    {
        CheckLabelGeometry(logits, labels);
        const KarnelView<const Scalar> values = Memory_.State_->View(logits);
        const KarnelView<const Scalar> indices = Memory_.State_->View(labels);
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        const Scalar scale = Scalar{1} / static_cast<Scalar>(rows);
        BasicDenseTensor<Scalar> loss = Memory_.Empty(1, 1);
        BasicDenseTensor<Scalar> derivative = Memory_.Empty(logits.Rows(), logits.Columns());
        const KarnelView<Scalar> gradient = Memory_.State_->WriteView(derivative);
        
        const auto RowLoss___ = [=] (size_t row)
        {
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indices[row], columns);
            const CrossEntropyRow<Scalar> normalize = NormalizeLogits(values, offset, columns, label, gradient);
            WriteCrossEntropyGradient(gradient, offset, columns, label, normalize, scale);
            return label == columns ? std::numeric_limits<Scalar>::quiet_NaN() : (normalize.Loss(values[offset + label]) * scale);
        };
        Scalar* result = loss.WriteData();
        Memory_.State_->CountUp.Reduction();
        if (Memory_.State_->Gpu()) Memory_.State_->Submitted(
            Reduction::Submit(Memory_.ComputeQueue(), rows, RowLoss___, result));
        else if (!Reduction::CPU(rows, RowLoss___, *result)) throw std::runtime_error("Cross-entropy reduction failed");
        return {std::move(loss), std::move(derivative)};
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::CrossEntropyBackward(const BasicDenseTensor<Scalar> &logits, const BasicDenseTensor<Scalar> &labels)
    {
        return CrossEntropyDerivative_(nullptr, logits, labels);
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::CrossEntropyBackward(const BasicDenseTensor<Scalar> &seed, const BasicDenseTensor<Scalar> &logits, const BasicDenseTensor<Scalar> &label)
    {
        return CrossEntropyDerivative_(&seed, logits, label);
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::CrossEntropyDerivative_(const BasicDenseTensor<Scalar> *seed, const BasicDenseTensor<Scalar> &logits, const BasicDenseTensor<Scalar> &lables)
    {
        CheckLabelGeometry(logits, lables);
        if (seed && (seed->Rows() != 1 || seed->Columns() != 1)) 
            throw std::invalid_argument("Cross-entropy requirs a scalar gradient seed.");
        const KarnelView<const Scalar> values = Memory_.State_->View(logits);
        const KarnelView<const Scalar> indices = Memory_.State_->View(lables);
        const KarnelView<const Scalar> gain = seed ? Memory_.State_->View(*seed) : KarnelView<const Scalar>{};
        const size_t rows = static_cast<size_t>(logits.Rows());
        const size_t columns = static_cast<size_t>(logits.Columns());
        BasicDenseTensor<Scalar> out = Memory_.Empty(logits.Rows(), logits.Columns());
        const KarnelView<Scalar> gradient = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(rows, [=](size_t row){
            const size_t offset = row * columns;
            const size_t label = ClassIndex(indices[row], columns);
            const CrossEntropyRow<Scalar> normalizer = NormalizeLogits(values, offset, columns, label, gradient);
            const Scalar scale = (gain.Data ? gain[0] : Scalar{1})  / static_cast<Scalar>(rows);
            WriteCrossEntropyGradient(gradient, offset, columns, label, normalizer, scale);
        });
        return out;
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::MSE(const BasicDenseTensor<Scalar> &input, const BasicDenseTensor<Scalar> &target)
    {
        RequireSameShape(input, target);
        const KarnelView a = Memory_.State_->View(input);
        const KarnelView b = Memory_.State_->View(target);
        BasicDenseTensor<Scalar> out = Memory_.Empty(1, 1);
        const size_t count = Elements(input.Rows(), input.Columns());
        const auto SquaredError___ = [=](size_t i){
            const Scalar delta = a[i] - b[i];
            return delta * delta;
        };
        Scalar* dst = out.WriteData();
        const Scalar divisor = static_cast<Scalar>(count);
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

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::MSEBackward(const BasicDenseTensor<Scalar> &seed, const BasicDenseTensor<Scalar> &input, const BasicDenseTensor<Scalar> &target)
    {
        return MSEDerivative_(&seed, input, target);
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::MSEDerivative_(const BasicDenseTensor<Scalar>* seed, const BasicDenseTensor<Scalar>& input, const BasicDenseTensor<Scalar>& target)
    {
        RequireSameShape(input, target);
        if (seed && (seed->Rows() != 1 || seed->Columns() != 1))
        {
            throw std::invalid_argument("Dense MSE requires a scalar gradiant seed.");
        }
        const KarnelView a = Memory_.State_->View(input);
        const KarnelView b = Memory_.State_->View(target);
        const auto gain = seed ? Memory_.State_->View(*seed) : KarnelView<const Scalar>{};
        BasicDenseTensor<Scalar> out = Memory_.Empty(input.Rows(), input.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out);
        const size_t count = Elements(input.Rows(), input.Columns());
        const Scalar scale = (Scalar{2} / static_cast<Scalar>(count));
        Memory_.State_->ForEach(count, [=](size_t i){
            dst[i] = (a[i] - b[i]) * ((gain.Data ? gain[0] : Scalar{1}) * scale);
        });
        return out;
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::MSEBackward(const BasicDenseTensor<Scalar>& input, const BasicDenseTensor<Scalar>& target)
    {
        return MSEDerivative_(nullptr, input, target);
    }
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::CrossEntropy(const BasicDenseTensor<float> &logits, const BasicDenseTensor<float> &labels);
    template std::pair<BasicDenseTensor<float>, BasicDenseTensor<float>> BasicArithmetiOfDT<float>::CrossEntropyWithGradient(const BasicDenseTensor<float> &logits, const BasicDenseTensor<float> &labels);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::CrossEntropyBackward(const BasicDenseTensor<float> &logits, const BasicDenseTensor<float> &labels);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::CrossEntropyBackward(const BasicDenseTensor<float> &seed, const BasicDenseTensor<float> &logits, const BasicDenseTensor<float> &label);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::CrossEntropyDerivative_(const BasicDenseTensor<float> *seed, const BasicDenseTensor<float> &logits, const BasicDenseTensor<float> &lables);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::MSE(const BasicDenseTensor<float> &input, const BasicDenseTensor<float> &target);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::MSEBackward(const BasicDenseTensor<float> &seed, const BasicDenseTensor<float> &input, const BasicDenseTensor<float> &target);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::MSEDerivative_(const BasicDenseTensor<float>* seed, const BasicDenseTensor<float>& input, const BasicDenseTensor<float>& target);
    template BasicDenseTensor<float> BasicArithmetiOfDT<float>::MSEBackward(const BasicDenseTensor<float>& input, const BasicDenseTensor<float>& target);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::CrossEntropy(const BasicDenseTensor<double> &logits, const BasicDenseTensor<double> &labels);
    template std::pair<BasicDenseTensor<double>, BasicDenseTensor<double>> BasicArithmetiOfDT<double>::CrossEntropyWithGradient(const BasicDenseTensor<double> &logits, const BasicDenseTensor<double> &labels);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::CrossEntropyBackward(const BasicDenseTensor<double> &logits, const BasicDenseTensor<double> &labels);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::CrossEntropyBackward(const BasicDenseTensor<double> &seed, const BasicDenseTensor<double> &logits, const BasicDenseTensor<double> &label);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::CrossEntropyDerivative_(const BasicDenseTensor<double> *seed, const BasicDenseTensor<double> &logits, const BasicDenseTensor<double> &lables);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::MSE(const BasicDenseTensor<double> &input, const BasicDenseTensor<double> &target);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::MSEBackward(const BasicDenseTensor<double> &seed, const BasicDenseTensor<double> &input, const BasicDenseTensor<double> &target);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::MSEDerivative_(const BasicDenseTensor<double>* seed, const BasicDenseTensor<double>& input, const BasicDenseTensor<double>& target);
    template BasicDenseTensor<double> BasicArithmetiOfDT<double>::MSEBackward(const BasicDenseTensor<double>& input, const BasicDenseTensor<double>& target);
}
#endif