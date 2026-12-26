// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../Support/Support.hpp"

#if defined(SN_ONEMATH_ENABLED) && (defined(SN_OB_OPENBLAS) || defined(SN_OB_NETLIB) || defined(SN_OB_MKLCPU) || defined(SN_OB_ARMPL))
namespace SuperNovaTests
{
    using namespace BidirectionalInMemGraph::ComputerDetail;

    template<class Input>
    void CheckTrainingStep()
    {
        using Scalar = TrainingScalar<Input>;
        using Updates = TrainingUpdates<Input>;
        TrainingMemory<Input> memory(DenseMathBackend::OneMathCPU);
        BasicArithmetiOfDT<TrainingScalar<Input>> math(memory);
        Updates update(memory);

        const std::array<Input, 2> data{Input{2}, Input{3}};
        const auto input = memory.template UploadTraining<Input>(data, 1, 2);
        const auto weight = memory.Empty(2, 1);
        memory.Fill(weight, Scalar{1});
        const auto output = memory.Empty(1, 1);
        math.Gemm(output, input, weight, false);
        BOOST_CHECK_THROW(memory.template UploadTraining<Input>(data, 2, 2), std::invalid_argument);
        const auto target = memory.Empty(1, 1, true);
        const auto delta = math.MSEBackward(output, target);
        const auto gradient = memory.Empty(2, 1);
        math.Gemm(gradient, input.Transpose(), delta, false);
        const typename Updates::Block block{weight, gradient, {}, {}};
        update.Apply(std::span{&block, 1}, 0.125, nullptr);
        memory.Wait();
        BOOST_CHECK_EQUAL(weight.Data()[0], Scalar{-1.5});
        BOOST_CHECK_EQUAL(weight.Data()[1], Scalar{-2.75});
    }

    BOOST_AUTO_TEST_SUITE(dense_precision)
    BOOST_AUTO_TEST_CASE(treaining_inputs)
    {
        CheckTrainingStep<float>();
        CheckTrainingStep<double>();
        CheckTrainingStep<sycl::half>();
        CheckTrainingStep<oneapi::math::bfloat16>();
        CheckTrainingStep<int8_t>();
        CheckTrainingStep<int16_t>();
        CheckTrainingStep<int32_t>();
        CheckTrainingStep<int64_t>();
        CheckTrainingStep<uint8_t>();
        CheckTrainingStep<uint16_t>();
        CheckTrainingStep<uint32_t>();
        CheckTrainingStep<uint64_t>();
    }

    BOOST_AUTO_TEST_CASE(owned_input_and_precision)
    {
        static_assert(std::is_same_v<TrainingScalar<sycl::half>, float>);
        static_assert(std::is_same_v<TrainingScalar<oneapi::math::bfloat16>, float>);
        static_assert(std::is_same_v<TrainingScalar<double>, double>);
        static_assert(!TrainingInput<bool>);

        TrainingMemory<int64_t> memory(DenseMathBackend::OneMathCPU);
        std::array<int64_t, 2> input{1, (int64_t{1} << 32) + 1};
        const auto tensor = memory.UploadTraining<int64_t>(input, 1, 2);
        input.fill(0);
        BOOST_CHECK_EQUAL(tensor.Data()[0], 1.0);
        BOOST_CHECK_EQUAL(tensor.Data()[1], 4294967297.0);
    }

    BOOST_AUTO_TEST_CASE(accumulation_and_loss)
    {
        BasicSyncDenseTensor<double> memory(DenseMathBackend::OneMathCPU);
        BasicArithmetiOfDT<double> math(memory);
        const std::array<double, 2> values{1.0 + 1e-10, -1.0};
        auto a = memory.Upload(values, 1, 2);
        auto b = memory.Empty(2, 1);
        memory.Fill(b, 1);
        auto out = memory.Empty(1, 1);
        memory.Fill(out, 1);
        math.Gemm(out, a, b, true, true);
        memory.Wait();
        BOOST_CHECK_SMALL(out.Data()[0] - (1 + 1e-10), 1e-14);

        const auto logits = memory.Empty(1, 2, true);
        const auto labels = memory.Empty(1, 1, true);
        const auto [loss, gradient] = math.CrossEntropyWithGradient(logits, labels);
        memory.Wait();
        BOOST_CHECK_SMALL(loss.Data()[0] - std::log(2.0), 1e-12);
        BOOST_CHECK_SMALL(gradient.Data()[0] + 0.5, 1e-12);
        BOOST_CHECK_SMALL(gradient.Data()[1] - 0.5, 1e-12);
        const auto backward = math.CrossEntropyBackward(logits, labels);
        memory.Wait();
        BOOST_CHECK_SMALL(backward.Data()[1] - 0.5, 1e-12);

        using Updates = BasicParameterUpdateKernels<double>;
        Updates updates(memory);
        const auto weight = memory.Empty(1, 2, true);
        const Updates::Block block{weight, gradient, memory.Empty(1, 2, true), memory.Empty(1, 2, true)};
        const auto coefficients = Updates::AdamStep(0.01, 0.9, 0.999, 1e-8, 1);
        updates.Apply(std::span{&block, 1}, 0, &coefficients);
        memory.Wait();
        BOOST_CHECK_SMALL(weight.Data()[0] - 0.01 / (1 + 2e-8), 1e-12);
        BOOST_CHECK_SMALL(weight.Data()[1] + 0.01 / (1 + 2e-8), 1e-12);
    }
    BOOST_AUTO_TEST_SUITE_END()
}
#endif
