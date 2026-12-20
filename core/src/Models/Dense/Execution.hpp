// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <SuperNova>

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    using Tensor = ComputerDetail::DenseTensor;
    using Memory = ComputerDetail::SyncDenseTensor;
    using Math = ComputerDetail::ArithmetiOfDT;
    
    void Require(bool condition, const char* messege);

    size_t Elements(size_t rows, size_t columns);
    void Download(Memory& memory, const Tensor& tensor, std::vector<float>& output);
    void CheckGradient(const TensorDescription& parameter, const Tensor& gradient);

    // Each revision owns immutable descriptors. Cache indexes and copies of metadata only.
    // APC pointers are borrowed from the admitted pass.
    struct Layout final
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
        Layout(const DensePass& pass, const Memory& memory);
    };

    Tensor ReadParameter(const DensePass& pass, const Layout& layout, size_t tensor, Memory& memory);

    class Execution final 
    {
    public:
        using ExecutionSchedules = ComputerDetail::ExecutionSchedules;
        struct Value 
        {
            Tensor View;
            uint32_t Parameter{NO_TENSOR};
            bool Transposed{};
        };
    private:
        std::vector<Value> Values_;
        std::vector<Tensor> PackedWeights_;
        struct Schedule 
        {
            std::vector<uint32_t> LastUse;
            std::vector<bool> InPlace;
            std::vector<ComputerDetail::DenseActivation> FusedBias;
            uint32_t End{};
            uint32_t FusedLossGradient{NO_TENSOR};
        };

        ProgramDense Program_;
        std::array<Schedule, static_cast<size_t>(ExecutionSchedules::Count)> Schedules_;

        Schedule Compile(size_t outputs, bool loss = true) const;

    public:
        explicit Execution(ProgramDense program);

        bool UsesClassTargets() const noexcept;
        const ProgramDense& Program() const noexcept {return Program_;}
        void ValidateParameters(const ModelSnapshot& snapshot) const;
        std::vector<Tensor> Run(const DensePass& pass, const Layout& layout, const DenseBatch& batch, 
            DenseRunMode mode, Memory& memory, Math& math, bool loss = true);
    };
}