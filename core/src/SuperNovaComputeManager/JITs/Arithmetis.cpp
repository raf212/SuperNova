// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail 
{
    using GSCF = GemmStorage<const float>;

    enum class AccumState : uint8_t
    {
        ON = 1,
        OFF = 0
    };

    void ArithmetiOfDT::Uniform(DenseTensor out, float bound, RandomStream stream)
    {
        const KarnelView dest = Memory_.State_->WriteView(out);
        const size_t count = Elements(out.Rows(), out.Columns());
        if (!std::isfinite(bound) || bound <= UNSIGNED_ZERO ||  
            (count - 1) > (UINT64_MAX - stream.Offset)) 
        {
            throw std::invalid_argument("Invalid dense uniform bound or random stream range");
        }
    #if defined (_WIN32)
        if (Memory_.State_->Gpu()) 
        {
            std::vector<float> values(count);
            for (size_t i = 0; i < count; i++) 
                values[i] = stream.UniformSample(i, -bound, bound);
            DenseTensor staged;
            try 
            {
                staged = Memory_.Upload(values, out.Rows(), out.Columns());
                Memory_.Copy(out, staged);
                Memory_.Wait();
            }
            catch (...)
            {
                try {Memory_.ComputeQueue().wait();}
                catch (...) {}
                throw;
            }
            return;
        }
    #endif
        Memory_.State_->ForEach(count, [=](size_t i){
            dest[i] = stream.UniformSample(i, -bound, bound);
        });
    }

    void ArithmetiOfDT::PreciseCpuGemm_(DenseTensor out, const DenseTensor& left, const DenseTensor& right, 
        bool accumulate, PreciseRightOperand* prepared_right)
    {
        // Promote only the recurrent forward projections, preserving FP32 tensor storage.
        // oneMath performs the reduction in FP64.
        sycl::queue& queue_c = Memory_.ComputeQueue();
        const auto Promote___ = [](const DenseTensor& tensor, std::vector<double>& result)
        {
            result.resize(Elements(tensor.Rows(), tensor.Columns()));
            if (tensor.ColumnStride() == 1) 
            {
                for (int64_t r = 0; r < tensor.Rows(); r++) std::copy_n(tensor.Data() +(r * tensor.RowStride()),
                    tensor.Columns(), result.data() + (r * tensor.Columns()));
            }
            else 
            {
                for (int64_t r = 0; r < tensor.Rows(); r++)
                {
                    for (int64_t c = 0; c < tensor.Columns(); c++)
                    {
                        result[(r * tensor.Columns()) + c] = tensor.Data()[r * tensor.RowStride() + (c * tensor.ColumnStride())];
                    }
                }
            }
        };

        auto& [a, right_scratch, c] = Memory_.State_->PreciseGemmScratch;
        Promote___(left, a);
        if (prepared_right) 
        {
            const DenseTensor& source = prepared_right->Source_;
            if (source.Data() != right.Data() || source.Rows() != right.Rows() || 
                source.Columns() != right.Columns() || source.RowStride() != right.RowStride() ||
                source.ColumnStride() != right.ColumnStride()) 
            {
                Promote___(right, prepared_right->Values_);
                prepared_right->Source_ = right;
            }
        }
        else Promote___(right, right_scratch);
        std::vector<double>& b = prepared_right ? prepared_right->Values_ : right_scratch;
        if (accumulate) Promote___(out, c);
        else c.resize(Elements(out.Rows(), out.Columns()));
        const oneapi::math::transpose no_transpose = oneapi::math::transpose::nontrans;
    #if defined (SN_OB_OPENBLAS) && !defined (SN_OB_NETLIB) && !defined (SN_OB_MKLCPU) && !defined (SN_OB_ARMPL)
        if (queue_c.get_device().has(sycl::aspect::usm_system_allocations)) 
        {
            oneapi::math::blas::row_major::gemm(queue_c, no_transpose, no_transpose,
                out.Rows(), out.Columns(), left.Columns(), 1.0, a.data(), left.Columns(),
                b.data(), right.Columns(), accumulate ? 1.0 : 0.0, c.data(), out.Columns()).wait_and_throw();
        }
        else
    #endif
        {
            const sycl::property_list flags{sycl::property::buffer::use_host_ptr{}};
            sycl::buffer<double> av(a.data(), sycl::range<1>{a.size()}, flags);
            sycl::buffer<double> bv(b.data(), sycl::range<1>{b.size()}, flags);
            sycl::buffer<double> cv(c.data(), sycl::range<1>{c.size()}, flags);
            av.set_write_back(false);
            bv.set_write_back(false);
            oneapi::math::blas::row_major::gemm(queue_c, no_transpose, no_transpose, out.Rows(), out.Columns(),
                left.Columns(), 1.0, av, left.Columns(), bv, right.Columns(),
                accumulate ? 1.0 : 0.0, cv, out.Columns());
            queue_c.wait_and_throw();       
        }

        for (int64_t row = 0; row < out.Rows(); row++) 
        {
            std::copy_n(c.data() + (row * out.Columns()), out.Columns(), out.WriteData() + (row * out.RowStride()));
        }
        Memory_.State_->CountUp.Gemm();
        return;
    }

    void ArithmetiOfDT::Gemm(DenseTensor out, const DenseTensor &left, const DenseTensor &right, 
        bool accumulate, bool precise_cpu, PreciseRightOperand* prepared_right)
    {
        if (
            OneMathInfo::IsGPU(out.Device()) != Memory_.State_->Gpu() ||
            OneMathInfo::IsGPU(left.Device()) != OneMathInfo::IsGPU(out.Device()) ||
            OneMathInfo::IsGPU(right.Device()) != OneMathInfo::IsGPU(out.Device()) ||
            out.Rows() != left.Rows() || out.Columns() != right.Columns() ||
            left.Columns() != right.Rows() || out.ColumnStride() != 1 || 
            out.RowStride() < out.Columns()
        ) 
        {
            throw std::invalid_argument("Dense GEMM geometry or residency differs");
        }
        Memory_.State_->WriteView(out);
        Memory_.State_->View(left);
        Memory_.State_->View(right);
        RequireDisJoint(out, left);
        RequireDisJoint(out, right);

        if (precise_cpu && !Memory_.State_->Gpu()) PreciseCpuGemm_(out, left, right, accumulate, prepared_right);

        sycl::queue& queue_c = Memory_.ComputeQueue();
        const  auto Prepare___ = [&](const DenseTensor& input)
        {
            const bool trans = input.ColumnStride() != 1 || input.RowStride() < input.Columns();
            const int64_t rows = trans ? input.Columns() : input.Rows();
            const int64_t stride = trans ? input.ColumnStride() : input.RowStride();
            const int64_t columns = trans ? input.Rows() : input.Columns();
            const int64_t inner_stride = trans ? input.RowStride() : input.ColumnStride();
            if (inner_stride == 1 && stride >= columns &&
                static_cast<size_t>(rows) <= (input.ExtentOfTensor() / stride)) 
            {
                return input;
            }

            DenseTensor view = Memory_.Empty(input.Rows(), input.Columns());
            Memory_.Copy(view, input);
            Memory_.State_->CountUp.PackedGemm(Elements(input.Rows(), input.Columns()) * sizeof(float));
            return view;
        };

        const DenseTensor a = Prepare___(left);
        const DenseTensor b = Prepare___(right);
        const bool trans_a = a.ColumnStride() != 1 || (a.RowStride() < a.Columns());
        const bool trans_b = b.ColumnStride() != 1 || (b.RowStride() < b.Columns());
        const bool padded = static_cast<size_t>(out.Rows()) <= (out.ExtentOfTensor() / out.RowStride());
        DenseTensor c = padded ? out : Memory_.Empty(out.Rows(), out.Columns());

        if (!padded && accumulate)
        {
            Memory_.Copy(c, out);
            Memory_.State_->CountUp.PackedGemm(Elements(out.Rows(), out.Columns()) * sizeof(float));
        }
        const RowMajorGemm geometry{
            left.Rows(), right.Columns(), left.Columns(),
            trans_a ? a.ColumnStride() : a.RowStride(),
            trans_b ? b.ColumnStride() : b.RowStride(), c.RowStride(),
            trans_a, trans_b, 
            static_cast<float>(accumulate ? AccumState::ON : AccumState::OFF) 
        };

        const GSCF a_storage{a.Data(), a.ExtentOfTensor()};
        const GSCF b_storage{b.Data(), b.ExtentOfTensor()};
        const GemmStorage<float> c_storage{c.WriteData(), c.ExtentOfTensor()};
        Memory_.State_->CountUp.Gemm();
        if (Memory_.State_->Gpu())
        {
            Memory_.State_->Submitted(SubmitOneMathGemm(queue_c, geometry, a_storage, b_storage, c_storage));
        }
        else 
        {
            HostOneMathGemm(queue_c, geometry, a_storage, b_storage, c_storage);
        }
        if (!padded) 
        {
            Memory_.Copy(out, c);
            Memory_.State_->CountUp.PackedGemm(Elements(out.Rows(), out.Columns()) * sizeof(float));
        }
    }

    void ArithmetiOfDT::Add(DenseTensor out, const DenseTensor &input)
    {
        RequireSameShape(out, input);
        const KarnelView dst = Memory_.State_->WriteView(out);
        const KarnelView src = Memory_.State_->View(input);
        RequireDisJoint(out, input);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), 
            [=](size_t i){
                dst[i] += src[i];
        });
    }

    void ArithmetiOfDT::Tanh(DenseTensor out)
    {
        const KarnelView dst = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            dst[i] = sycl::tanh(dst[i]);
        });
    }

    void ArithmetiOfDT::TanhBackward(DenseTensor gradient, const DenseTensor &activation)
    {
        RequireSameShape(gradient, activation);
        const KarnelView grad = Memory_.State_->WriteView(gradient);
        const KarnelView value = Memory_.State_->View(activation);
        RequireDisJoint(gradient, activation);
        Memory_.State_->ForEach(Elements(gradient.Rows(), gradient.Columns()), [=](size_t i){
            grad[i] *= 1.0f - value[i] * value[i];
        });
    }

    void ArithmetiOfDT::AddBias(DenseTensor out, const DenseTensor &bias, DenseActivation activation)
    {
        (void)activation;
        if (bias.Rows() != 1 || bias.Columns() != out.Columns()) 
        {
            throw std::invalid_argument("Dense bias must have one row matching the output width");
        }

        const KarnelView dst = Memory_.State_->WriteView(out);
        const KarnelView src = Memory_.State_->View(bias);
        const size_t columns = static_cast<size_t>(out.Columns());
        RequireDisJoint(out, bias);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            const float sum = dst[i] + src[i % columns];
            switch (activation) 
            {
                case DenseActivation::Identity: dst[i] = sum; break;
                case DenseActivation::Relu: dst[i] = sum <= 0.0f ? 0.0f : sum; break;
                case DenseActivation::Tanh: dst[i] = sycl::tanh(sum); break;
            }
        });
    }

    void ArithmetiOfDT::AddBiasPair(DenseTensor out, const DenseTensor &first, const DenseTensor &second)
    {
        if (first.Rows() != 1 || second.Rows() != 1 || first.Columns() != out.Columns() || 
            second.Columns() != out.Columns()) 
            throw std::invalid_argument("Dense bias pair has incompatible geometry");
        RequireDisJoint(out, first);
        RequireDisJoint(out, second);
        const KarnelView dst = Memory_.State_->WriteView(out);
        const KarnelView left = Memory_.State_->View(first);
        const KarnelView right = Memory_.State_->View(second);
        const size_t columns = static_cast<size_t>(out.Columns());
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t index){
            const size_t col = index % columns;
            const float with_first = dst[index] + left[col];
            dst[index] = with_first + right[col];
        });
    }

    DenseTensor ArithmetiOfDT::Relu(const DenseTensor input)
    {
        const KarnelView src = Memory_.State_->View(input);
        DenseTensor out = Memory_.Empty(input.Rows(), input.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            const float x = src[i];
            dst[i] = (x <= 0.0f) ? 0.0f : x;
        });
        return out;
    }

    DenseTensor ArithmetiOfDT::ReluBakward(const DenseTensor &gradient, const DenseTensor &activation)
    {
        RequireSameShape(gradient, activation);
        const KarnelView grad = Memory_.State_->View(gradient);
        const KarnelView activation_view = Memory_.State_->View(activation);
        const DenseTensor out_view = Memory_.Empty(gradient.Rows(), gradient.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out_view);
        Memory_.State_->ForEach(Elements(out_view.Rows(), out_view.Columns()), [=](size_t i){
            dst[i] = (activation_view[i] <= 0.0f) ? 0.0f : grad[i];
        });
        return out_view;
    }

    DenseTensor ArithmetiOfDT::SumRows(const DenseTensor &input)
    {
        const KarnelView src = Memory_.State_->View(input);
        DenseTensor out_view = Memory_.Empty(1, input.Columns());
        float* dst = out_view.WriteData();
        const size_t rows = static_cast<size_t>(input.Rows());
        const size_t columns = static_cast<size_t>(input.Columns());
        Memory_.State_->CountUp.Reduction();
        Memory_.State_->ForEach(columns, [=](size_t column){
            float sum{};
            for (size_t row = 0; row < rows; row++)
            {
                sum += src[(row * columns) + column];
            }
            dst[column] = sum;
        });
        return out_view;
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
        RequireSameShape(input, target);
        if (seed.Rows() != 1 || seed.Columns() != 1) 
        {
            throw std::invalid_argument("Dense MSE requires a scalar gradiant seed.");
        }
        const KarnelView a = Memory_.State_->View(input);
        const KarnelView b = Memory_.State_->View(target);
        const KarnelView gain = Memory_.State_->View(seed);
        DenseTensor out = Memory_.Empty(input.Rows(), input.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out);
        const size_t count = Elements(input.Rows(), input.Columns());
        const float scale = (2.0f / static_cast<float>(count));
        Memory_.State_->ForEach(count, [=](size_t i){
            dst[i] = (a[i] - b[i]) * (gain[0] * scale);
        });
        return out;
    }

    DenseTensor ArithmetiOfDT::SGD(DenseTensor weigt, const DenseTensor &gradient, double lr)
    {
        RequireSameShape(weigt, gradient);
        const KarnelView w = Memory_.State_->WriteView(weigt);
        const KarnelView g = Memory_.State_->View(gradient);
        if (!(lr >= 0 && lr <= std::numeric_limits<float>::max())) 
        {
            throw std::invalid_argument("Invalid learning rate");
        }
        const float lr_f = static_cast<float>(lr);
        if (lr != 0 && lr_f == 0) 
        {
            throw std::invalid_argument("Learning rate underflows fp32");   
        }
        RequireDisJoint(weigt, gradient);
        Memory_.State_->CountUp.Optimizer();
        Memory_.State_->ForEach(Elements(weigt.Rows(), weigt.Columns()), [=](size_t i){
            w[i] -= lr_f * g[i];
        });
        return weigt;
    }
}
#endif