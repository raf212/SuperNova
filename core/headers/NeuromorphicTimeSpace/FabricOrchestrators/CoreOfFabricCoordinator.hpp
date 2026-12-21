// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "../../AdaptivePackedCellContainer/AdaptivePackedCellContainer.hpp"
#include "../../Models/ModelIR/Constructor/DenseModelIR.hpp"

namespace BidirectionalInMemGraph
{
    struct RawPackedCellAllocator;
    class RelocatableSlabStorage;

    struct CoreOfFabricCoordinator
    {
        using RevisionRootAtomic = GMI::Dense::DMEState::RevisionRootAtomic;
        using ModelId = GMI::ModelId;
        /// UNCHECKED
        static constexpr size_t MODEL_DESCRIPTION_LEN = 0u;
        static constexpr size_t WORK_RECORD_WIDTH_OF_FABRIC = 0u;
        static constexpr size_t DEFAULT_FABRIC_CONTROLIO_LENGTH = 512u;
        ///--------------------------
        
        static constexpr uint8_t FORMAT_VERSION = 4u;

        struct RelationDomains final
        { 
            bool Horizontal {false};
            bool Vertical {false};
            bool Available(FabricSegments domain) const noexcept;
        };

        struct RelationDomainCounts final 
        {
            uint32_t Horizontal {ADS::APC_INDEX_BOUND_SENTINAL};
            uint32_t Vertical {ADS::APC_INDEX_BOUND_SENTINAL};
            bool Valid(FabricSegments domain) noexcept;
        };

        // Groups describe consecutive slots. IDs remain Fabric-wide.
        struct SlotLayoutGroup final
        {
            uint32_t SlotCount{};
            uint32_t CellCapacity{};
            uint32_t BatchCapacity{};
            uint16_t RegionMask{};
            ModelId ReservedFor{GMI::NO_MODEL};
            RelationDomains Domains{true, true};
        };

        struct alignas(uint64_t) SlotLayoutRecord
        {
            uint64_t NumericalOffset{}, MatrixOffset{};
            uint32_t CellCapacity{}, BatchCapacity{};
            uint16_t RegionMask{};
            ModelId ReservedFor{GMI::NO_MODEL};
            uint32_t DAGRank{};
            RelationDomainCounts RelationRows{};
            constexpr unsigned RegionCount() const noexcept {return std::popcount(RegionMask);}
        };
        static constexpr uint64_t SLOT_LAYOUT_CELLS = sizeof(SlotLayoutRecord) / sizeof(uint64_t);
 
        enum class FabricBackigOwnership : uint8_t
        {
            NONE = 0,
            OWNED = 1,
            BORROWED = 2
        };

        enum class NumericalCachePolicy
        {
            ON_DEMAND = 0,
            PRE_TOUCHED = 1
        };

        enum class RecordBookInternalIndexing : uint8_t
        {
            BEGIN64 = 0,
            END64 = 1,
        };

        struct FabricInitConf final
        {
            std::filesystem::path SegmentPoolPath{};
            const RawPackedCellAllocator* HostAlloc{};
            NumericalCachePolicy Cache{};
            uint64_t MaxCheckPointCells{uint64_t{1} << 27}; // it should be free ram * .8;-> MAX for that system based on runtime
            GMI::ModelIR ModelDescription{};
            uint64_t DynamicRevision{1};
            uint64_t MaxNumericalCells{LIMIT_OF_CELL_COUNT};
            uint64_t MaxMetadataCells{LIMIT_OF_CELL_COUNT};
            // Online installation is opt-in on a v4 Fabric. 
            // Zero means the initial IR fixes the corresponding directory capacity.
            uint32_t MaxModelCount{};
            uint64_t ModelDirectoryCapacityCells{};
            //optional
            std::span<const uint32_t> SlotDAGRanks{};
        };

        struct alignas(64) FabricCache final
        {
            friend class SlabToFabricConverterAndCordinator;
            friend class RelocatableSlabStorage;
        public:
            uint32_t FormateVersion_{UNSIGNED_ZERO};
            ///FABRIC CONSTRUCTION
            uint32_t PerAPCRuntimeCellCount_{UNSIGNED_ZERO};
            uint32_t CountOfAPC_{UNSIGNED_ZERO};
            uint64_t SlabCellCount_{UNSIGNED_ZERO};

            // RECORD BOOK / SEGMENT POOL
            uint64_t RecordBookBeginIndex_{UNSIGNED_ZERO};
            uint64_t RecordBookEndIndex_{UNSIGNED_ZERO};
            uint64_t SegmentPoolBegin_{UNSIGNED_ZERO};
            uint32_t FirstFreeIdx_{UNSIGNED_ZERO};

            // EDGE GEOMETRY
            uint32_t MaxDirectParentsPerAxis_{UNSIGNED_ZERO};
            uint64_t EdgeTableRecordWidth_{UNSIGNED_ZERO};

            ///MATRIX CONSTRUCTION
            uint8_t ActiveRegionCount_{UNSIGNED_ZERO};
            uint16_t ActiveRegionMask_{UNSIGNED_ZERO};
            uint32_t MatrixViewRowCellCount_{UNSIGNED_ZERO};
            uint32_t MatrixBatchCapacity_{UNSIGNED_ZERO};
            uint64_t RegionAlignmentCellCount_{UNSIGNED_ZERO};

            // HOT TABLE BEGIN INDICES
            uint64_t HorizontalEdgeBeginIdx_{UNSIGNED_ZERO};
            uint64_t VerticalEdgeBeginIdx_{UNSIGNED_ZERO};
            uint64_t HandleTableBeginIndex_{UNSIGNED_ZERO};
            uint64_t MatrixViewTableBeginIndex_{UNSIGNED_ZERO};
            bool HasDefaultRegionTable_{false};

            ///Model Info
            GMI::ModelStorageDiaphragm ModelDiaphragm_ = GMI::ModelStorageDiaphragm{};

            //Model directory capacity
            uint64_t SegmentPoolDiskByteOffset_{};
            uint64_t LayoutMatrixCellCount_{};

            constexpr bool HasRelationDomains() const noexcept{return MaxDirectParentsPerAxis_ != UNSIGNED_ZERO;}
            constexpr uint64_t RelationRowCount(FabricSegments domain) const noexcept
            {
                if (!HasRelationDomains()) return 0;
                if (domain != FabricSegments::VALUE_PARENT_EDGE_TABLE_H &&
                    domain != FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V) return 0;
                // Format 4 edge rows are indexed by Fabric-wide slot.
                return CountOfAPC_;
            }
            constexpr uint64_t SlotLayoutTableBegin() const noexcept
            {
                return LocalModelDirectoryEnd_() - uint64_t{CountOfAPC_} * SLOT_LAYOUT_CELLS;
            }
        private:
            FabricCache* Construct(uint64_t* data) noexcept
            {
                return std::construct_at(reinterpret_cast<FabricCache*>(data), *this);
            }
            constexpr uint64_t LocalModelDirectoryEnd_() const noexcept
            {
                return ModelDiaphragm_.LocalDirectoryBeginIdx_ + ModelDiaphragm_.DirectoryCellCount_;
            }
        };

        struct VolatileFabricCache final
        {
            FabricExecutionGate ExecutionGate_{};
            FabricBackigOwnership BackingOwnership_ = FabricBackigOwnership::NONE;
            std::atomic<bool> FabricInitialized_{false};
            std::atomic<bool> InitializationInProgress_{false};
            std::atomic<uint64_t> SealedDAGRevision_{UNSIGNED_ZERO};
            std::atomic<bool> TrackDAGRevision_{false};
            SchemaDefinition::RegionSchemaTable DefaultRegionTable_{};
            uint64_t HotCellCount_{UNSIGNED_ZERO};
            uint64_t* StorageBasePtr_{nullptr};
            uint64_t* SlabBasePtr_{nullptr};
            std::vector<GMI::SlotAssignment> SlotAssignments_{};
            GMI::ModelSessionClaims ModelClaims_{};
            std::unordered_map<ModelId, std::shared_ptr<RevisionRootAtomic>> DenseRoots_{};
        };

        struct DetachFabric final
        {
            uint64_t* Slab_{nullptr};
            uint64_t CellCount_{UNSIGNED_ZERO};
            FabricBackigOwnership Ownership_ = FabricBackigOwnership::NONE;

            explicit constexpr operator bool() const noexcept
            {
                return Slab_ != nullptr && CellCount_ != UNSIGNED_ZERO;
            }
        };
        
        static bool IsValidEdgeTable(FabricSegments table_class) noexcept;
        static size_t DefaultFabricAlignment16Cell(size_t value) noexcept;
        static uint64_t GetStartingOfAnyFabricTable_(FabricSegments table_class) noexcept;

        struct FabricSegmentBounds
        {
            uint64_t BeginIndex = UNSIGNED_ZERO;
            uint64_t EndIndex = UNSIGNED_ZERO;
            FabricSegments OwnerTableOfTheBounds{};
            bool IsValid = false;  
        };

        static constexpr uint8_t RECORD_BOOK_WIDTH = static_cast<uint8_t>(RecordBookInternalIndexing::END64) + 1u;
        static constexpr uint8_t FABRIC_UNIT_COUNT = sizeof(FabricCache) / sizeof(uint64_t);
        static constexpr uint8_t RECORD_BOOK_INTERNAL_SEGMENT_COUNT = static_cast<uint8_t>(FabricSegments::SEGMENT_POOL) + 1;
    };

    namespace GMI
    {
        using CFC = CoreOfFabricCoordinator;
        // Each model's 64-byte description owns its configuration and
        // incoming-dependency ranges. The array data is flat/relocatable.
        // Directory order: Descriptions, Dependencies, Layers, LayerAPCs, Dynamics.
        ModelIR GetModelIR(
            const CFC::FabricCache& cache,
            const uint64_t* hot
        ) noexcept;
    }
}
