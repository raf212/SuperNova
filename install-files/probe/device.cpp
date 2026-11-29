#include <sycl/sycl.hpp>

#include <atomic>
#include <exception>
#include <iostream>
#include <string_view>

class SuperNovaProbeKernel;

int main(int argc, char** argv)
{
    if (argc != 2 || (std::string_view{argv[1]} != "cpu" && std::string_view{argv[1]} != "gpu"))
        return 2;
    const bool GPU = std::string_view{argv[1]} == "gpu";
    for (const auto& Device : sycl::device::get_devices())
    {
        if (GPU ? !Device.is_gpu() : !Device.is_cpu())
            continue;
        const auto Name = Device.get_info<sycl::info::device::name>();
        std::cerr << "Testing SYCL " << argv[1] << " kernel on " << Name << '\n';
        try
        {
            std::atomic<bool> AsyncFailure{false};
            int Value = 0;
            {
                sycl::queue Queue{Device, [&AsyncFailure, &Name](sycl::exception_list Errors) noexcept {
                    if (Errors.empty())
                        return;
                    AsyncFailure.store(true, std::memory_order_relaxed);
                    try
                    {
                        std::rethrow_exception(Errors.front());
                    }
                    catch (const std::exception& Error)
                    {
                        std::cerr << Name << ": " << Error.what() << '\n';
                    }
                    catch (...)
                    {
                        std::cerr << Name << ": unknown asynchronous SYCL error\n";
                    }
                }};
                sycl::buffer<int, 1> Buffer{&Value, sycl::range<1>{1}};
                Queue.submit([&](sycl::handler& Handler) {
                    auto Output = Buffer.get_access<sycl::access::mode::write>(Handler);
                    Handler.single_task<SuperNovaProbeKernel>([=] { Output[0] = 42; });
                });
                Queue.wait_and_throw();
            }
            if (AsyncFailure.load(std::memory_order_relaxed))
                continue;
            if (Value == 42)
            {
                std::cout << "SYCL " << argv[1] << " kernel passed on " << Name << std::endl;
                return 0;
            }
            std::cerr << Name << ": unexpected kernel result " << Value << '\n';
        }
        catch (const std::exception& Error)
        {
            std::cerr << Name << ": " << Error.what() << '\n';
        }
    }
    std::cerr << "No usable SYCL " << argv[1] << " executed the test kernel.\n";
    return 1;
}
