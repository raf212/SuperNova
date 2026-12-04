#include <atomic>
#include <cstdint>
#include <memory>
#include <type_traits>

#ifndef __cpp_lib_atomic_wait
#error "C++20 atomic wait/notify is unavailable"
#endif

struct WideAtomicProbe
{
    std::uint64_t low;
    std::uint64_t high;
};

static_assert(
    std::is_trivially_copyable_v<WideAtomicProbe>,
    "Atomic probe type must be trivially copyable."
);

std::atomic<WideAtomicProbe> wide{
    WideAtomicProbe{0u, 0u}
};

int main(int argc, char**)
{
    alignas(std::atomic_ref<std::uint64_t>::required_alignment)
    std::uint64_t word = static_cast<std::uint64_t>(argc);

    std::atomic_ref<std::uint64_t> ref(word);
    ref.store(1u, std::memory_order_release);
    const auto value = ref.load(std::memory_order_acquire);

    std::atomic<std::uint32_t> signal{0u};
    signal.store(static_cast<std::uint32_t>(argc), std::memory_order_relaxed);
    signal.wait(0u, std::memory_order_acquire);
    signal.notify_all();

    std::atomic<std::shared_ptr<const std::uint64_t>> published;
    published.store(std::make_shared<const std::uint64_t>(value), std::memory_order_release);
    const auto snapshot = published.load(std::memory_order_acquire);

    // SuperNova also performs atomic operations on wider trivially-copyable
    // control records. On Linux/Clang/GCC these can lower to the compiler
    // runtime helpers __atomic_load/__atomic_store/__atomic_compare_exchange,
    // which are supplied by libatomic on targets where they are not lock-free.
    WideAtomicProbe expected = wide.load(std::memory_order_acquire);
    const WideAtomicProbe desired{
        expected.low + 1u,
        expected.high + static_cast<std::uint64_t>(argc)
    };

    wide.store(desired, std::memory_order_release);
    (void)wide.compare_exchange_strong(
        expected,
        desired,
        std::memory_order_acq_rel,
        std::memory_order_acquire
    );

    return *snapshot == 1u ? 0 : 1;
}
