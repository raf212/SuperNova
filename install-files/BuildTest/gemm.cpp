#include <sycl/sycl.hpp>
#include <oneapi/math/blas.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{
using oneapi::math::transpose;

constexpr std::size_t M = 2;
constexpr std::size_t N = 4;
constexpr std::size_t K = 3;
constexpr std::size_t INPUT_STRIDE = 4;
constexpr std::size_t OUTPUT_STRIDE = 5;

constexpr std::array<float, M * INPUT_STRIDE> A{1, 2, 3, 90, 4, 5, 6, 90};
constexpr std::array<float, N * INPUT_STRIDE> B{
    7, 8, 9, 90, 10, 11, 12, 90, -1, 2, 1, 90, 2, -2, 1, 90
};
constexpr std::array<float, M * OUTPUT_STRIDE> INITIAL{1, 1, 1, 1, -5, 1, 1, 1, 1, -7};

constexpr auto EXPECTED = [] {
    auto result = INITIAL;
    for (std::size_t row = 0; row < M; ++row)
        for (std::size_t col = 0; col < N; ++col)
            for (std::size_t inner = 0; inner < K; ++inner)
                result[row * OUTPUT_STRIDE + col] +=
                    A[row * INPUT_STRIDE + inner] * B[col * INPUT_STRIDE + inner];
    return result;
}();

void Check(const std::array<float, M * OUTPUT_STRIDE>& result)
{
    std::cout << "Actual:   ";
    for (float value : result)
        std::cout << value << ' ';
    std::cout << "\nExpected: ";
    for (float value : EXPECTED)
        std::cout << value << ' ';
    std::cout << std::endl;

    for (std::size_t index = 0; index < result.size(); ++index)
    {
        if (!std::isfinite(result[index]) || std::abs(result[index] - EXPECTED[index]) > 1e-4f)
            throw std::runtime_error("Incorrect GEMM result or overwritten padding.");
    }
}

void RunCpu(sycl::queue& queue)
{
    auto a = A;
    auto b = B;
    auto result = INITIAL;
    {
        sycl::buffer<float, 1> left(a.data(), sycl::range<1>(a.size()));
        sycl::buffer<float, 1> right(b.data(), sycl::range<1>(b.size()));
        sycl::buffer<float, 1> output(result.data(), sycl::range<1>(result.size()));
        oneapi::math::blas::row_major::gemm(queue, transpose::nontrans, transpose::trans,
            M, N, K, 1.0f, left, INPUT_STRIDE, right, INPUT_STRIDE, 1.0f, output, OUTPUT_STRIDE);
        queue.wait_and_throw();
    } // Buffer destruction copies the result back to the host.
    Check(result);
}

void RunGpu(sycl::queue& queue)
{
    if (!queue.get_device().has(sycl::aspect::usm_device_allocations))
        throw std::runtime_error("Requested GPU lacks device USM support.");

    const auto release = [&queue](float* pointer) { sycl::free(pointer, queue); };
    using Allocation = std::unique_ptr<float, decltype(release)>;
    Allocation a(sycl::malloc_device<float>(A.size(), queue), release);
    Allocation b(sycl::malloc_device<float>(B.size(), queue), release);
    Allocation c(sycl::malloc_device<float>(INITIAL.size(), queue), release);
    if (!a || !b || !c)
        throw std::runtime_error("Device USM allocation failed.");

    std::array<float, M * OUTPUT_STRIDE> result{};
    try
    {
        const std::vector<sycl::event> copies{
            queue.memcpy(a.get(), A.data(), sizeof(A)),
            queue.memcpy(b.get(), B.data(), sizeof(B)),
            queue.memcpy(c.get(), INITIAL.data(), sizeof(INITIAL))
        };

        // The same physical output is column-major C^T. Reverse the operands
        // and swap m and n so the accelerator writes the same padded layout.
        const auto done = oneapi::math::blas::column_major::gemm(
            queue, transpose::trans, transpose::nontrans, N, M, K,
            1.0f, b.get(), INPUT_STRIDE, a.get(), INPUT_STRIDE, 1.0f, c.get(), OUTPUT_STRIDE, copies);

        queue.submit([&](sycl::handler& handler) {
            handler.depends_on(done);
            handler.memcpy(result.data(), c.get(), sizeof(result));
        }).wait_and_throw();
        queue.wait_and_throw();
    }
    catch (...)
    {
        // Keep the USM allocations and the host output alive until the queue drains.
        queue.wait();
        throw;
    }
    Check(result);
}
}

int main(int argc, char** argv)
{
    const std::string_view mode = argc == 2 ? argv[1] : "";
    if (mode != "--cpu" && mode != "--gpu")
    {
        std::cerr << "Usage: supernova-onemath-probe --cpu|--gpu\n";
        return 2;
    }

    try
    {
        const bool gpu = mode == "--gpu";
        std::atomic<bool> async_failed{false};
        const auto errors = [&async_failed](sycl::exception_list list) noexcept {
            if (list.empty())
                return;
            async_failed.store(true, std::memory_order_relaxed);
            try
            {
                std::rethrow_exception(*list.begin());
            }
            catch (const std::exception& error)
            {
                std::cerr << "Asynchronous SYCL failure: " << error.what() << '\n';
            }
            catch (...)
            {
                std::cerr << "Unknown asynchronous SYCL failure.\n";
            }
        };
        sycl::queue queue = gpu ? sycl::queue{sycl::gpu_selector_v, errors}
                                : sycl::queue{sycl::cpu_selector_v, errors};
        std::cout << "Device: " << queue.get_device().get_info<sycl::info::device::name>() << '\n'
                  << "GEMM path: " << (gpu ? "device USM" : "CPU buffers") << std::endl;
        if (gpu)
            RunGpu(queue);
        else
            RunCpu(queue);
        if (async_failed.load(std::memory_order_relaxed))
            throw std::runtime_error("GEMM reported an asynchronous SYCL failure.");
        std::cout << "[ PASS ] oneMath GEMM" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "[ FAIL ] " << error.what() << std::endl;
        return 1;
    }
}
