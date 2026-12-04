#pragma once
#include "../../Components/CkpRegion.hpp"
#include "../RNG/RandomGeneration.hpp"

#if defined (SN_ONEMATH_ENABLED)
    #include "GemmMath.hpp"
#endif

namespace BidirectionalInMemGraph::ComputerDetail 
{
    enum class DenseMathBackend : uint8_t
    {
        OneMathCPU = 0,
        OneMathGPU = 1
    };

    struct DenseTensor final
    {
    private:
        friend class ArithmetiOfDT;
        float* Writable_{};
    public:
        const float* Data{};
        int64_t Rows{}, Columns{}, RowStride{}, ColumnStride{};
        size_t ExtentOfTensor{};
        std::shared_ptr<void> Lease{};
        bool Device{};

        DenseTensor Transpose() const;
        DenseTensor Slice(bool rows, int64_t start, int64_t count) const;
        DenseTensor Flat() const;
        // Available only for allocations and explicitly writable borrows.
        float* WriteData() const;

        bool operator==(const DenseTensor& other) const noexcept
        {
            return Rows == other.Rows && Columns == other.Columns;
        }
        bool operator!=(const DenseTensor& other) const noexcept {return !(*this == other);}
    };

    struct AdamCoefficients final
    {
        double Beta1, Beta2, StepSize, SecondScale, Epsilon;
    };

    struct OneMathInfo
    {
        static bool HasOneMath() noexcept;
        static bool HasOneMathCPU() noexcept;
        static bool HasOneMathGPU() noexcept;
    };

    class SyncDenseTensor final
    {
        
    };

    class ArithmetiOfDT final
    {
        struct StateOfADT;
        std::unique_ptr<StateOfADT> State_;
    public:
        explicit ArithmetiOfDT(DenseMathBackend backend);
        ~ArithmetiOfDT();

        static AdamCoefficients AdapStep(
            double lr, double beta1, double beta2, 
            double epsilon, uint64_t step
        );

        static DenseTensor Borrow(const float* data, int64_t rows, int64_t columns, 
            int64_t stride, size_t extent, bool device = false);
        static DenseTensor BorrowWritable(float* data, int64_t rows, int64_t columns,
            int64_t stride, size_t extent, bool device = false);
        DenseTensor Empty(int64_t rows, int64_t columns, bool zero = false);
        // Device transfers are enqueued. Keep host storage alive until Wait().
        DenseTensor Upload(std::span<const float> values, int64_t rows, int64_t columns);
        void Download(const DenseTensor& input, std::span<float> output);
        void Copy(DenseTensor out, const DenseTensor& input);
        void Fill(DenseTensor out, float value);
        void Uniform(DenseTensor out, float bound, RandomStream stream);
        DenseTensor Contiguous(const DenseTensor& input);
        void Gemm(DenseTensor out, const DenseTensor& left, const DenseTensor& right, bool accumulate);
        void Add(DenseTensor out, const DenseTensor& input);
        void Tanh(DenseTensor out);
        void TanhBackward(DenseTensor gradient, const DenseTensor& activation);
        void AddBias(DenseTensor out, const DenseTensor& bias);
        DenseTensor Relu(const DenseTensor input);
        DenseTensor ReluBakward(const DenseTensor& grediant, const DenseTensor& output);
        DenseTensor SumRows(const DenseTensor& input);
        DenseTensor MSE(const DenseTensor& input, const DenseTensor& terget);
        DenseTensor MSEBackward(
            const DenseTensor& seed, 
            const DenseTensor& input,
            const DenseTensor& target
        );
        DenseTensor SGD(DenseTensor weigt, const DenseTensor& grediant, double lr);
        void Adam(
            DenseTensor weight, DenseTensor first, DenseTensor second,
            const DenseTensor& gradient, const AdamCoefficients& coefficients
        );
        void Wait();

    #if defined (SN_ONEMATH_ENABLED)
        static bool SupportsGPU(const sycl::device& device);
        static std::optional<sycl::device> FindGpu();
        void BindQuieue(sycl::queue& queue);
        sycl::event Tail();
        void Wait(const sycl::event& tail);
    #endif
    };
}