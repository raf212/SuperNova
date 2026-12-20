// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 

#include "../../../AdaptivePackedCellContainer/APCOrchestrators/SchemaOrchestratorForRegion.hpp"

///GMI - Refers to (global model information)
namespace BidirectionalInMemGraph::GMI
{
    using ModelId = uint16_t;
    inline constexpr ModelId NO_MODEL = 0;
    inline constexpr uint32_t MAX_MODEL_COUNT = UINT16_MAX;

    enum class ModelRepresentation : uint8_t
    {
        NONE = 0,
        GHGF_GRAPH = 2,
        DENSE_TENSOR_STATE = 3
    };
    static constexpr ModelRepresentation LAST_DEFINED_MODEL_IDX = ModelRepresentation::DENSE_TENSOR_STATE;

    enum class LearningSystemKind
    {
        NONE = 0,
        BACKPROPAGATION = 1,
        GHGF_LOCAL = 2
    };
    
    struct alignas(uint64_t) ModelDependency final
    {
        ModelId Producer{MAX_MODEL_COUNT};
        ModelId Consumer{MAX_MODEL_COUNT};
        MacroColumnOfAPC ProducerRegion{};
        MacroColumnOfAPC ConsumerRegion{};
        uint32_t Flags{};
    };

    // LayerAPCs[local_index] is authoritative construction/reconstruction order.
    // Slot is the physical APC slot; it need not equal local_index.
    struct alignas(uint64_t) ModelAPC final
    {
        uint32_t Slot{ADS::APC_INDEX_BOUND_SENTINAL};
        uint32_t Generation{};  // Zero until the APC is constructed.
        uint32_t Role{}; // Interpreted by the owning model family.
        uint32_t Reserved{};
        bool operator==(const ModelAPC& other) const noexcept
        {
            return Slot == other.Slot &&
                Generation == other.Generation &&
                Role == other.Role &&
                Reserved == other.Reserved;
        }
    };

    struct alignas(uint64_t) LayerDescription final
    {
        uint32_t OperatorId{};       // Model-specific operation descriptor ID.
        uint32_t FirstAPCRecord{};  // Index into ModelIR::LayerAPCs.
        uint32_t APCCount{};        // Ordered active assignments.
        uint32_t APCCapacity{};     // Includes reserved, unassigned records.
    };

    struct alignas(64) IndividualModelDescription
    {
        uint32_t Instance{};
        ModelRepresentation Model{ModelRepresentation::NONE};
        uint8_t StructuralADaptationAllowed{static_cast<uint8_t>(false)};
        uint16_t Reserved{};

        uint64_t ConfByteOffset{};
        uint64_t ConfByteCount{};

        uint32_t FirstLayer{}; // Index into ModelIR::Layers.
        uint32_t LayerCount{};
        uint32_t FirstDependency{};
        uint32_t DependencyCount{};

        uint64_t StructureRevision{1};

        uint64_t Unused_[2]{};
    };

    struct alignas(uint64_t) ModelStorageDiaphragm final
    {
        uint64_t LocalDirectoryBeginIdx_{UNSIGNED_ZERO};
        uint64_t DirectoryCellCount_{UNSIGNED_ZERO};
        uint16_t ModelCount_{UNSIGNED_ZERO};
        uint16_t ModelCapacity_{UNSIGNED_ZERO};
        uint32_t ModelDependencyCount_{UNSIGNED_ZERO};
        uint32_t LayerCount_{UNSIGNED_ZERO};
        uint32_t APCRecordCount_{UNSIGNED_ZERO};
        uint64_t ModelDynamicsByteCount_{UNSIGNED_ZERO};
        uint64_t DynamicsRevision_{1};
    };

    // Each layer owns a different, capacity-bounded subarray of the serialized
    // ModelAPC directory. These are views, not persistent pointers.
    struct LayerAPCArray final
    {
        std::span<const ModelAPC> Active{};
        std::span<const ModelAPC> Storage{};
        bool Present{false};

        const ModelAPC* At(size_t position) const noexcept
        {
            return position < Active.size() ? &Active[position] : nullptr;
        }
    };

    struct LayerBuildDescription final
    {
        uint32_t OperatorId{};
        uint32_t MaxAllowedAPCs{};
        std::vector<ModelAPC> APCs{};
    };

    struct BuildModelDescriptionIndivisually final
    {
        uint32_t Instance{};
        ModelRepresentation Model{ModelRepresentation::NONE};
        bool StructuralADaptationAllowed{false};
        uint64_t StructureRevision{1};
        std::vector<std::byte> Configuration{};
        std::vector<ModelDependency> Dependencies{}; // Incoming dependencies, Consumer==Instance.
        std::vector<LayerBuildDescription> Layers{};
    };

    struct SlotAssignment final
    {
        uint32_t RecordIndex{ADS::APC_INDEX_BOUND_SENTINAL};
        ModelId Owner{NO_MODEL};
    };

    struct ModelSessionClaims final
    {
        std::mutex Mutex;
        std::unordered_set<uint32_t> Slots;
        std::atomic<uint32_t> ActiveCount{};
        // Model runtimes own the payload type. A live or quarantined image
        // prevents backing replacement until the owning runtime releases it.
        std::unordered_map<ModelId, std::any> Publications;
    };

    enum class ModelInstallResult : uint8_t
    {
        Installed = 0,
        Busy = 1,
        Invalid = 2,
        NO_IDS = 3,
        NO_Capacity = 4,
        Failed
    };

    constexpr bool IsModelCountRepresentable(size_t count) noexcept {return count < MAX_MODEL_COUNT;}
    constexpr bool IsModelIdValid(uint32_t id) noexcept
    {
        return id > NO_MODEL && id < MAX_MODEL_COUNT;
    }

    class ModelGraphView;
}