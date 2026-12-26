// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <SuperNova>

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    using Tensor = ComputerDetail::DenseTensor;
    using Memory = ComputerDetail::SyncDenseTensor;
    
    void Require(bool condition, const char* messege);

    size_t Elements(size_t rows, size_t columns);
    template<class Scalar>
    void Download(ComputerDetail::BasicSyncDenseTensor<Scalar>& memory, const ComputerDetail::BasicDenseTensor<Scalar>& tensor, std::vector<Scalar>& output);
    template<class Scalar>
    void CheckGradient(const TensorDescription& parameter, const ComputerDetail::BasicDenseTensor<Scalar>& gradient);

    // Each revision owns immutable descriptors. Cache indexes and copies of metadata only.
    // APC pointers are borrowed from the admitted pass.
    template<class Scalar>
    struct BasicLayout final
    {
        using TileIndexes = std::vector<size_t>;
        struct Binding 
        {
            size_t Region, PhysicalOffset, LogicalOffset, Count;
        };
        struct UpdateGroup 
        {
            size_t Region, PhysicalOffset, LogicalOffset, Rows, Columns, PhysicalStride;
        };
        struct TileCoverage
        {
            bool FullRows{}, FullColumns{};
        };

        uint64_t Revision{};
        std::vector<TileIndexes> Tiles;
        std::vector<size_t> Extents;
        std::vector<std::vector<Binding>> Bindings;
        std::vector<std::vector<UpdateGroup>> Updates;
        std::vector<TileCoverage> Coverage;
        std::vector<bool> FitsPackingBudget;
        bool GroupPacks{};
        BasicLayout(const DensePass& pass, const ComputerDetail::BasicSyncDenseTensor<Scalar>& memory);
    };

    using Layout = BasicLayout<float>;

    template<class Scalar>
    ComputerDetail::BasicDenseTensor<Scalar> ReadParameter(const DensePass& pass, const BasicLayout<Scalar>& layout, size_t tensor, ComputerDetail::BasicSyncDenseTensor<Scalar>& memory);

    template<class Scalar>
    class BasicExecution final
    {
        using Tensor = ComputerDetail::BasicDenseTensor<Scalar>;
        using Memory = ComputerDetail::BasicSyncDenseTensor<Scalar>;
        using Math = ComputerDetail::BasicArithmetiOfDT<Scalar>;
    public:
        using ExecutionSchedules = ComputerDetail::ExecutionSchedules;
        struct Value 
        {
            Tensor View;
            uint32_t Parameter{NO_TENSOR};
            bool Transposed{};
        };
    private:
        struct Schedule 
        {
            std::vector<uint32_t> LastUse;
            std::vector<bool> InPlace;
            std::vector<ComputerDetail::DenseActivation> FusedBias;
            uint32_t End{};
            uint32_t FusedLossGradient{NO_TENSOR};
        };
        std::vector<Value> Values_;
        std::vector<Tensor> PackedWeights_;
        std::optional<std::pair<uint64_t, uint64_t>> PackedVersion_;
        ProgramDense Program_;
        std::array<Schedule, static_cast<size_t>(ExecutionSchedules::Count)> Schedules_;

        Schedule Compile(size_t outputs, bool loss = true) const;

    public:
        explicit BasicExecution(ProgramDense program);

        bool UsesClassTargets() const noexcept;
        const ProgramDense& Program() const noexcept {return Program_;}
        void ValidateParameters(const ModelSnapshot& snapshot) const;
        std::vector<Tensor> Run(const DensePass& pass, const BasicLayout<Scalar>& layout, const DenseBatch_t<Scalar>& batch,
            DenseRunMode mode, Memory& memory, Math& math, bool loss = true, bool retain_packed = false);


        std::span<const Tensor> RetainedPacked() const noexcept
        {
            return PackedVersion_ ? std::span<const Tensor>{PackedWeights_} : std::span<const Tensor>{};
        }

        void AdvancedPacked(const DensePass& pass) noexcept
        {
            if (PackedVersion_) PackedVersion_ = std::pair{pass.model.StructureRevision, pass.ParameterEpoch + 1};
        }

        void ClearPacked() noexcept
        {
            PackedWeights_.clear();
            PackedVersion_.reset();
        }
    };
}
