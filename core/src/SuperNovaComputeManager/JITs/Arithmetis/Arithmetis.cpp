// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../oneMath/Dense/State.hpp"

#if defined (SN_ONEMATH_ENABLED)
#include <oneapi/math/blas.hpp>

namespace BidirectionalInMemGraph::ComputerDetail 
{
    enum class AccumState : uint8_t
    {
        ON = 1,
        OFF = 0
    };

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::Uniform(BasicDenseTensor<Scalar> out, Scalar bound, RandomStream stream)
    {
        const KarnelView dest = Memory_.State_->WriteView(out);
        const size_t count = Elements(out.Rows(), out.Columns());
        if (!std::isfinite(bound) || bound <= UNSIGNED_ZERO ||  
            (count - 1) > (UINT64_MAX - stream.Offset)) 
        {
            throw std::invalid_argument("Invalid dense uniform bound or random stream range");
        }
        // oneMath's distribution constructor may throw. Keep it on the host
        // so the CUDA device image has no dependency on the C++ exception runtime.
        if (Memory_.State_->Gpu()) 
        {
            std::vector<Scalar> values(count);
            for (size_t i = 0; i < count; i++) 
                values[i] = stream.UniformSample(i, -bound, bound);
            BasicDenseTensor<Scalar> staged;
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
        for (size_t i = 0; i < count; i++) dest[i] = stream.UniformSample(i, -bound, bound);
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::PreciseCpuGemm_(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar>& left, const BasicDenseTensor<Scalar>& right,
        bool accumulate, PreciseRightOperand* prepared_right)
    {
        // Promote only the recurrent forward projections, preserving tensor storage.
        // oneMath performs the reduction in FP64.
        sycl::queue& queue_c = Memory_.ComputeQueue();
        const auto Promote___ = [](const BasicDenseTensor<Scalar>& tensor, std::vector<double>& result)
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
            const BasicDenseTensor<Scalar>& source = prepared_right->Source_;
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

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::Gemm(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar> &left, const BasicDenseTensor<Scalar> &right,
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

        if (precise_cpu && !Memory_.State_->Gpu()) return PreciseCpuGemm_(out, left, right, accumulate, prepared_right);

        sycl::queue& queue_c = Memory_.ComputeQueue();
        const  auto Prepare___ = [&](const BasicDenseTensor<Scalar>& input)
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

            BasicDenseTensor<Scalar> view = Memory_.Empty(input.Rows(), input.Columns());
            Memory_.Copy(view, input);
            Memory_.State_->CountUp.PackedGemm(Elements(input.Rows(), input.Columns()) * sizeof(Scalar));
            return view;
        };

        const BasicDenseTensor<Scalar> a = Prepare___(left);
        const BasicDenseTensor<Scalar> b = Prepare___(right);
        const bool trans_a = a.ColumnStride() != 1 || (a.RowStride() < a.Columns());
        const bool trans_b = b.ColumnStride() != 1 || (b.RowStride() < b.Columns());
        const bool padded = static_cast<size_t>(out.Rows()) <= (out.ExtentOfTensor() / out.RowStride());
        BasicDenseTensor<Scalar> c = padded ? out : Memory_.Empty(out.Rows(), out.Columns());

        if (!padded && accumulate)
        {
            Memory_.Copy(c, out);
            Memory_.State_->CountUp.PackedGemm(Elements(out.Rows(), out.Columns()) * sizeof(Scalar));
        }
        const RowMajorGemm geometry{
            left.Rows(), right.Columns(), left.Columns(),
            trans_a ? a.ColumnStride() : a.RowStride(),
            trans_b ? b.ColumnStride() : b.RowStride(), c.RowStride(),
            trans_a, trans_b, 
            static_cast<float>(accumulate ? AccumState::ON : AccumState::OFF) 
        };

        const GemmStorage<const Scalar> a_storage{a.Data(), a.ExtentOfTensor()};
        const GemmStorage<const Scalar> b_storage{b.Data(), b.ExtentOfTensor()};
        const GemmStorage<Scalar> c_storage{c.WriteData(), c.ExtentOfTensor()};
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
            Memory_.State_->CountUp.PackedGemm(Elements(out.Rows(), out.Columns()) * sizeof(Scalar));
        }
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::Add(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar> &input)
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

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::Tanh(BasicDenseTensor<Scalar> out)
    {
        const KarnelView dst = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            dst[i] = sycl::tanh(dst[i]);
        });
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::TanhBackward(BasicDenseTensor<Scalar> gradient, const BasicDenseTensor<Scalar> &activation)
    {
        RequireSameShape(gradient, activation);
        const KarnelView grad = Memory_.State_->WriteView(gradient);
        const KarnelView value = Memory_.State_->View(activation);
        RequireDisJoint(gradient, activation);
        Memory_.State_->ForEach(Elements(gradient.Rows(), gradient.Columns()), [=](size_t i){
            grad[i] *= Scalar{1} - value[i] * value[i];
        });
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::AddBias(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar> &bias, DenseActivation activation)
    {
        if (bias.Rows() != 1 || bias.Columns() != out.Columns()) 
        {
            throw std::invalid_argument("Dense bias must have one row matching the output width");
        }

        const KarnelView dst = Memory_.State_->WriteView(out);
        const KarnelView src = Memory_.State_->View(bias);
        const size_t columns = static_cast<size_t>(out.Columns());
        RequireDisJoint(out, bias);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            const Scalar sum = dst[i] + src[i % columns];
            switch (activation) 
            {
                case DenseActivation::Identity: dst[i] = sum; break;
                case DenseActivation::Relu: dst[i] = sum <= Scalar{0} ? Scalar{0} : sum; break;
                case DenseActivation::Tanh: dst[i] = sycl::tanh(sum); break;
            }
        });
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::AddBiasPair(BasicDenseTensor<Scalar> out, const BasicDenseTensor<Scalar> &first, const BasicDenseTensor<Scalar> &second)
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
            const Scalar with_first = dst[index] + left[col];
            dst[index] = with_first + right[col];
        });
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::RecurrentDerivative(BasicDenseTensor<Scalar> upstream, const BasicDenseTensor<Scalar> hidden,
        const BasicDenseTensor<Scalar> &recurrence, bool tanh)
    {
        RequireSameShape(upstream, hidden);
        RequireSameShape(upstream, recurrence);
        RequireDisJoint(upstream, hidden);
        RequireDisJoint(upstream, recurrence);
        const KarnelView dst = Memory_.State_->WriteView(upstream);
        const KarnelView output = Memory_.State_->View(hidden);
        const KarnelView carry = Memory_.State_->View(recurrence);
        Memory_.State_->ForEach(Elements(upstream.Rows(), upstream.Columns()), [=](size_t index){
            const Scalar value = output[index];
            const Scalar sum = dst[index] + carry[index];
            dst[index] = tanh ? sum * (Scalar{1} - (value * value)) : (value <= Scalar{0} ? Scalar{0} : sum);
        });
    }

    template<class Scalar>
    bool BasicArithmetiOfDT<Scalar>::RecurrentTemporal(BasicDenseTensor<Scalar> sequence, const BasicDenseTensor<Scalar> &hidden, const BasicDenseTensor<Scalar> &weight,
        size_t batch, bool tanh, bool backward, bool title_weight, bool *tiled, BasicDenseTensor<Scalar> trace_sum, BasicDenseTensor<Scalar> trace_combined)
    {
        if (tiled) *tiled = false;
        if (!Memory_.State_->Gpu() || !batch || sequence.Rows() <= 0 || 
            sequence.Columns() <= 0 || (static_cast<size_t>(sequence.Rows()) % batch) != 0) return false;

        const size_t width = static_cast<size_t>(sequence.Columns());
        const size_t steps = static_cast<size_t>(sequence.Rows()) / batch;
        // Preserve the recurrent dispatch limit even on devices with larger work groups.
        if (width > 512 || steps < 2 || batch > SIZE_MAX / width) return false;

        sycl::queue& queue = Memory_.ComputeQueue();
        const KarnelInfoOfDT::TemporalLimits& limits = Memory_.State_->RecurrentLimits();
        if (width > limits.Lanes || width > limits.LocalBytes / sizeof(Scalar) / 2) return false;
        const size_t state_count = 2 * width;
        // An odd local pitch avoids aligned strides between neighboring output lanes.
        // Limit the experimental tile to 64 outputs to bound shared memory per batch example.
        const size_t pitch = width | size_t{1};
        const size_t tile_count = width * pitch;
        const bool cache = title_weight && tile_count && !backward && width <= 64 &&
            (state_count + tile_count) * sizeof(Scalar) <= limits.LocalBytes;
        if (tiled) *tiled = cache;
        if (weight.Rows() != sequence.Columns() || weight.Columns() != sequence.Columns() || 
            hidden.Columns() != sequence.Columns() || hidden.Rows() != (backward ? sequence.Rows() : static_cast<int64_t>(batch)))
            throw std::invalid_argument("Recurrent temporal geometry differs.");
        
        RequireDisJoint(sequence, hidden);
        RequireDisJoint(sequence, weight);
        const KarnelView values = Memory_.State_->WriteView(sequence);
        const KarnelView state = Memory_.State_->View(hidden);
        // Wide forward recurrence reads adjacent output columns for each input.
        // Materialize that layout once so all timesteps issue coalesced loads.
        const BasicDenseTensor<Scalar> recurrent_weight = !backward && width > 128 ?
            Memory_.Contiguous(weight.Transpose()).Transpose() : weight;
        const KarnelView matrix = Memory_.State_->View(recurrent_weight);
        for (const BasicDenseTensor<Scalar>& trace : {trace_sum, trace_combined})
        {
            if (trace.Data())
            {
                RequireSameShape(sequence, trace);
                RequireDisJoint(sequence, trace);
                RequireDisJoint(trace, sequence);
                RequireDisJoint(trace, hidden);
                RequireDisJoint(trace, weight);
            }
        }
        if (trace_sum.Data() && trace_combined.Data()) RequireDisJoint(trace_sum, trace_combined);
        const KarnelView<Scalar> traced_sum = trace_sum.Data() ? Memory_.State_->WriteView(trace_sum) : KarnelView<Scalar>{};
        const KarnelView<Scalar> traced_combined = trace_combined.Data() ? Memory_.State_->WriteView(trace_combined) : KarnelView<Scalar>{};

        Memory_.State_->Submitted(queue.submit([=](sycl::handler& command){
            sycl::local_accessor<Scalar, 1> scratch(sycl::range<1>{state_count + (cache ? tile_count : 0)}, command);
            command.parallel_for(sycl::nd_range<1>{sycl::range<1>{batch * width}, sycl::range<1>{width}}, 
            [=](sycl::nd_item<1> item)
            {
                const size_t row = item.get_group_linear_id();
                const size_t lane = item.get_local_linear_id();
                const size_t batch_lane = (row * width) + lane;
                const size_t matrix_start = lane * (backward ? matrix.ColumnStride : matrix.RowStride);
                const size_t matrix_step = backward ? matrix.RowStride : matrix.ColumnStride;
                const size_t local_start = state_count + lane;
                scratch[lane] = backward ? Scalar{0} : state[batch_lane];
                if (cache) for (size_t output = 0; output < width; output++) {
                    scratch[state_count + (lane * pitch) + output] = matrix[(lane * width) + output];
                }
                item.barrier(sycl::access::fence_space::local_space);
                for (size_t offset = 0; offset < steps; offset++) 
                {
                    const size_t from = (offset % 2) * width;
                    const size_t to = width - from;
                    const size_t time = backward ? steps - 1 - offset : offset;
                    const size_t index = time * (batch * width) + batch_lane;
                    Scalar sum = Scalar{0};
                    if (!backward || offset != 0) 
                    {
                        // Recover product and summation roundoff in a separate
                        // same-precision correction, particularly for cancelling gradients.
                        Scalar correction = Scalar{0};
                        for (size_t col = 0; col < width; col++) 
                        {
                            const Scalar factor = cache ? scratch[local_start + (col * pitch)] :
                                matrix.Data[matrix_start + (col * matrix_step)];
                            const Scalar operand = scratch[from + col];
                            const Scalar product = operand * factor;
                            const Scalar residual = sycl::fma(operand, factor, -product);
                            const Scalar adjusted = product - correction;
                            const Scalar next = sum + adjusted;
                            correction = ((next - sum) - adjusted) - residual;
                            sum = next;
                        }
                        sum -= correction;
                        // Compensation assumes finite intermediates. 
                        // Preserve the original IEEE propagation if that assumption fails.
                        if (!sycl::isfinite(sum)) 
                        {
                            sum = Scalar{0};
                            for (size_t col = 0; col < width; col++) 
                            {
                                const Scalar factor = cache ? scratch[local_start + (col * pitch)] :
                                    matrix.Data[matrix_start + (col * matrix_step)];
                                sum += scratch[from + col] * factor;
                            }
                        }
                    }
                    const Scalar combined = backward && !offset ? values[index] : values[index] + sum;
                    if (traced_sum.Data) traced_sum[index] = sum;
                    if (traced_combined.Data) traced_combined[index] = combined;
                    Scalar value;
                    if (backward) 
                    {
                        const Scalar output = state[index];
                        value = tanh ? combined * (Scalar{1} - (output * output)) : (output <= Scalar{0} ? Scalar{0} : combined);
                    }
                    else value = tanh ? sycl::tanh(combined) : (combined <= Scalar{0} ? Scalar{0} : combined);
                    values[index] = value;
                    scratch[to + lane] = value;
                    item.barrier(sycl::access::fence_space::local_space);
                }
            });
        }));
        Memory_.State_->CountUp.Temporal();
        return true;
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::Relu(const BasicDenseTensor<Scalar> input)
    {
        const KarnelView src = Memory_.State_->View(input);
        BasicDenseTensor<Scalar> out = Memory_.Empty(input.Rows(), input.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out);
        Memory_.State_->ForEach(Elements(out.Rows(), out.Columns()), [=](size_t i){
            const Scalar x = src[i];
            dst[i] = (x <= Scalar{0}) ? Scalar{0} : x;
        });
        return out;
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::ReluBakward(const BasicDenseTensor<Scalar>& gradient, const BasicDenseTensor<Scalar>& activation)
    {
        RequireSameShape(gradient, activation);
        const KarnelView grad = Memory_.State_->View(gradient);
        const KarnelView activation_view = Memory_.State_->View(activation);
        const BasicDenseTensor<Scalar> out_view = Memory_.Empty(gradient.Rows(), gradient.Columns());
        const KarnelView dst = Memory_.State_->WriteView(out_view);
        Memory_.State_->ForEach(Elements(out_view.Rows(), out_view.Columns()), [=](size_t i){
            dst[i] = (activation_view[i] <= Scalar{0}) ? Scalar{0} : grad[i];
        });
        return out_view;
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::ReluBackward(BasicDenseTensor<Scalar> gradient, const BasicDenseTensor<Scalar> &activation)
    {
        RequireSameShape(gradient, activation);
        RequireDisJoint(gradient, activation);
        const KarnelView grad = Memory_.State_->WriteView(gradient);
        const KarnelView value = Memory_.State_->View(activation);
        Memory_.State_->ForEach(Elements(gradient.Rows(), gradient.Columns()), [=](size_t i){
            if (value[i] <= Scalar{0}) grad[i] = Scalar{0};
        });
    }

    template<class Scalar>
    void BasicArithmetiOfDT<Scalar>::ReluInPlace(BasicDenseTensor<Scalar> activation)
    {
        const KarnelView value = Memory_.State_->WriteView(activation);
        Memory_.State_->ForEach(Elements(activation.Rows(), activation.Columns()), [=](size_t i){
            const Scalar input = value[i];
            value[i] = input <= Scalar{0} ? Scalar{0} : input;
        });
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::SumRows(const BasicDenseTensor<Scalar> &input)
    {
        const KarnelView src = Memory_.State_->View(input);
        BasicDenseTensor<Scalar> out_view = Memory_.Empty(1, input.Columns());
        Scalar* dst = out_view.WriteData();
        const size_t rows = static_cast<size_t>(input.Rows());
        const size_t columns = static_cast<size_t>(input.Columns());
        Memory_.State_->CountUp.Reduction();
        Memory_.State_->ForEach(columns, [=](size_t column){
            Scalar sum{};
            for (size_t row = 0; row < rows; row++)
            {
                sum += src[(row * columns) + column];
            }
            dst[column] = sum;
        });
        return out_view;
    }

    template<class Scalar>
    BasicDenseTensor<Scalar> BasicArithmetiOfDT<Scalar>::SGD(BasicDenseTensor<Scalar> weigt, const BasicDenseTensor<Scalar> &gradient, double lr)
    {
        RequireSameShape(weigt, gradient);
        const KarnelView w = Memory_.State_->WriteView(weigt);
        const KarnelView g = Memory_.State_->View(gradient);
        if (!(lr >= 0 && lr <= std::numeric_limits<Scalar>::max()))
        {
            throw std::invalid_argument("Invalid learning rate");
        }
        const Scalar lr_f = static_cast<Scalar>(lr);
        if (lr != 0 && lr_f == 0) 
        {
            throw std::invalid_argument("Learning rate underflows tensor precision");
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
#if defined (SN_ONEMATH_ENABLED)
namespace BidirectionalInMemGraph::ComputerDetail
{
    template class BasicArithmetiOfDT<float>;
    template class BasicArithmetiOfDT<double>;
}
#endif
