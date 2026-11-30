#include <sycl/sycl.hpp>
#include <oneapi/math/blas.hpp>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using oneapi::math::transpose;
// Padded physical matrices: A is 2x3, B is 2x3 (transposed for GEMM).
constexpr std::array<float, 8> A{1,2,3,90,4,5,6,90};
constexpr std::array<float, 8> B{7,8,9,90,10,11,12,90};
constexpr std::array<float, 6> Initial{1,1,-5,1,1,-7};
constexpr std::array<float, 6> Expected{51,69,-5,123,168,-7};

void Check(const std::array<float, 6>& result) {
    std::cout << "Actual:   ";
    for (float v : result) std::cout << v << ' ';
    std::cout << "\nExpected: ";
    for (float v : Expected) std::cout << v << ' ';
    std::cout << std::endl;
    for (std::size_t i=0; i<result.size(); ++i) {
        if (!std::isfinite(result[i]) || std::abs(result[i]-Expected[i]) > 1e-4f)
            throw std::runtime_error("Incorrect GEMM result or overwritten padding.");
    }
}

void CPU(sycl::queue& q) {
    auto a=A, b=B;
    auto c=Initial;
    {
        sycl::buffer<float,1> left(a.data(), sycl::range<1>(a.size()));
        sycl::buffer<float,1> right(b.data(), sycl::range<1>(b.size()));
        sycl::buffer<float,1> output(c.data(), sycl::range<1>(c.size()));
        oneapi::math::blas::row_major::gemm(q, transpose::nontrans, transpose::trans,
            2,2,3,1.0f,left,4,right,4,1.0f,output,3);
        q.wait_and_throw();
    } // output buffer destruction makes host data available
    Check(c);
}

void GPU(sycl::queue& q) {
    if (!q.get_device().has(sycl::aspect::usm_device_allocations))
        throw std::runtime_error("Requested GPU lacks device USM support.");
    const auto release=[&q](float* p) { if(p) sycl::free(p,q); };
    using Allocation=std::unique_ptr<float,decltype(release)>;
    Allocation a(sycl::malloc_device<float>(A.size(),q),release);
    Allocation b(sycl::malloc_device<float>(B.size(),q),release);
    Allocation c(sycl::malloc_device<float>(Initial.size(),q),release);
    if(!a || !b || !c) throw std::runtime_error("USM allocation failed.");
    std::array<float,6> result{};
    try {
        const std::vector<sycl::event> copies{
            q.memcpy(a.get(), A.data(), sizeof(A)),
            q.memcpy(b.get(), B.data(), sizeof(B)),
            q.memcpy(c.get(), Initial.data(), sizeof(Initial))};

            const auto done =
                oneapi::math::blas::column_major::gemm(
                    q,

                    transpose::trans,
                    transpose::nontrans,

                    2, 2, 3,

                    1.0f,

                    b.get(), 4,
                    a.get(), 4,

                    1.0f,

                    c.get(), 3,

                    copies
                );

        q.submit([&](sycl::handler& h){
            h.depends_on(done);
            h.memcpy(result.data(),c.get(),sizeof(result));
        }).wait_and_throw();
        q.wait_and_throw();
        Check(result);
    } catch (...) {
        // Drain pending device work before allocations and host result are released.
        q.wait();
        throw;
    }
}
}

int main(int argc,char** argv) {
    if (argc!=2 || (std::string_view(argv[1])!="--cpu" && std::string_view(argv[1])!="--gpu")) {
        std::cerr << "Usage: supernova-onemath-probe --cpu|--gpu\n";
        return 2;
    }
    try {
        const bool gpu=std::string_view(argv[1])=="--gpu";
        auto errors=[](sycl::exception_list list){
            if(!list.empty()) std::rethrow_exception(*list.begin());
        };
        sycl::queue q=gpu ? sycl::queue{sycl::gpu_selector_v,errors}
                          : sycl::queue{sycl::cpu_selector_v,errors};
        std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;
        std::cout << "GEMM path: " << (gpu?"device USM":"CPU buffers") << std::endl;
        if(gpu) GPU(q); else CPU(q);
        std::cout << "[ PASS ] oneMath GEMM" << std::endl;
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "[ FAIL ] " << e.what() << std::endl;
        return 1;
    }
}
