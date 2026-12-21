// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include <SuperNova>

namespace BidirectionalInMemGraph 
{
    using CFC = CoreOfFabricCoordinator;
    using SD = SchemaDefinition;
    using EB = EdgeBuilder;

    uint64_t StorageAllocationDef::MAX_LAYOUT_CELLS = std::min({
        LIMIT_OF_CELL_COUNT,
        static_cast<uint64_t>(SIZE_MAX / sizeof(uint64_t)),
        static_cast<uint64_t>(PTRDIFF_MAX / sizeof(uint64_t))
    });

    bool StorageAllocationDef::FabCacheValid(CFC::FabricCache& cache) noexcept
    {
        if (!IsSupportedSlotCount(cache.CountOfAPC_) ||
            (cache.HasRelationDomains() && !EB::IsBoundedRelationLocatorSize(
                cache.MaxDirectParentsPerAxis_, cache.CountOfAPC_
            )) ||
            !GMI::IsModelCountRepresentable(cache.ModelDiaphragm_.ModelCount_) ||
            cache.ModelDiaphragm_.DynamicsRevision_ == UNSIGNED_ZERO
        ) return false;

        return cache.LayoutMatrixCellCount_ != UNSIGNED_ZERO &&
            cache.ModelDiaphragm_.ModelCapacity_ >= cache.ModelDiaphragm_.ModelCount_ &&
            GMI::IsModelCountRepresentable(cache.ModelDiaphragm_.ModelCapacity_) &&
            cache.ActiveRegionMask_ == 0 &&
            (cache.HasRelationDomains() && cache.RelationRowCount(FabricSegments::VALUE_PARENT_EDGE_TABLE_H) <= cache.CountOfAPC_ &&
                cache.RelationRowCount(FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V) <= cache.CountOfAPC_);
    }

    std::optional<uint64_t> StorageAllocationDef::LocalRecords_(CFC::FabricCache& cache) noexcept
    {
        uint64_t local_records = uint64_t{cache.ModelDiaphragm_.ModelCount_} * (sizeof(GMI::IndividualModelDescription) / sizeof(uint64_t)) +
            cache.ModelDiaphragm_.ModelDependencyCount_ * (sizeof(GMI::ModelDependency) / sizeof(uint64_t)) +
            uint64_t{cache.ModelDiaphragm_.LayerCount_} * (sizeof(GMI::LayerDescription) / sizeof(uint64_t)) +
            uint64_t{cache.ModelDiaphragm_.APCRecordCount_} * (sizeof(GMI::ModelAPC) / sizeof(uint64_t));

        return local_records > LIMIT_OF_CELL_COUNT ? std::nullopt : std::optional<uint64_t>{local_records};
    }

    std::optional<uint64_t> StorageAllocationDef::DynamicRecords_(CFC::FabricCache& cache) noexcept
    {
        uint64_t dynamics = (cache.ModelDiaphragm_.ModelDynamicsByteCount_ / sizeof(uint64_t)) +
            (cache.ModelDiaphragm_.ModelDynamicsByteCount_ % sizeof(uint64_t) != UNSIGNED_ZERO);
        return dynamics > LIMIT_OF_CELL_COUNT ? std::nullopt : std::optional<uint64_t>{dynamics};
    }


    bool StorageAllocationDef::InitModelDescription_(CFC::FabricCache& cache, SegmentBounds& segments, uint64_t& cursor) noexcept
    {
        using FS = FabricSegments;
        std::optional<uint64_t> lrm = LocalRecords_(cache);
        std::optional<uint64_t> drm = DynamicRecords_(cache);

        if (
            !lrm.has_value() || !drm.has_value() || 
            lrm.value() > LIMIT_OF_CELL_COUNT - drm.value()
        ) 
        {
            return false;
        }

        cache.ModelDiaphragm_.DirectoryCellCount_ = lrm.value() + drm.value();
        const uint64_t layout_cells = uint64_t{cache.CountOfAPC_} * CFC::SLOT_LAYOUT_CELLS;
        if (layout_cells > (LIMIT_OF_CELL_COUNT - cache.ModelDiaphragm_.DirectoryCellCount_)) return false;
        cache.ModelDiaphragm_.DirectoryCellCount_ += layout_cells;

        if (cache.SegmentPoolDiskByteOffset_ != UNSIGNED_ZERO) 
        {
            if (cache.ModelDiaphragm_.DirectoryCellCount_ > cache.SegmentPoolDiskByteOffset_) return false;
            cache.ModelDiaphragm_.DirectoryCellCount_ = cache.SegmentPoolDiskByteOffset_;
        }

        const uint64_t directory_begin = cursor;
        const std::optional<uint64_t> aligned_end = AlignedLayoutEnd(
            directory_begin, cache.ModelDiaphragm_.DirectoryCellCount_, 1
        );
        if (!aligned_end) return false;
        if (cache.ModelDiaphragm_.DirectoryCellCount_ > (LIMIT_OF_CELL_COUNT - directory_begin))
        {
            return false;
        }
        CFC::FabricSegmentBounds& model_bounds = segments[static_cast<size_t>(FS::MODEL_DESCRIPTION)];
        model_bounds = {
            cursor,
            directory_begin + cache.ModelDiaphragm_.DirectoryCellCount_,
            FS::MODEL_DESCRIPTION,
            true
        };
        cache.ModelDiaphragm_.LocalDirectoryBeginIdx_ = directory_begin;
        cursor = *aligned_end;
        return true;
    }

    void StorageAllocationDef::InitHotCache_(CFC::FabricCache& cache, const SegmentBounds& segments) noexcept
    {
        using FS = FabricSegments;
        cache.RecordBookBeginIndex_ = SegmentBegin_(segments, FS::SLAB_RECORD_MAP);
        cache.RecordBookEndIndex_=segments[static_cast<size_t>(FabricSegments::SLAB_RECORD_MAP)].EndIndex;
        cache.MatrixViewTableBeginIndex_ = SegmentBegin_(segments, FS::MATRIX_VIEW_TABLE);
        cache.HorizontalEdgeBeginIdx_ = SegmentBegin_(segments, FS::VALUE_PARENT_EDGE_TABLE_H);
        cache.VerticalEdgeBeginIdx_ = SegmentBegin_(segments, FS::VOLATILE_PARENT_EDGE_TABLE_V);
        cache.HandleTableBeginIndex_ = SegmentBegin_(segments, FS::APC_HANDLE_TABLE);
        cache.SegmentPoolBegin_ = SegmentBegin_(segments, FS::SEGMENT_POOL);
        cache.SlabCellCount_= segments[static_cast<size_t>(FabricSegments::SEGMENT_POOL)].EndIndex;

    }


    bool StorageAllocationDef::BuildStorage(CFC::FabricCache& cache, uint64_t numerical_cells) noexcept
    {
        using FS = FabricSegments;

        if (!FabCacheValid(cache)) return false;

        cache.ActiveRegionCount_ = static_cast<uint8_t>(std::popcount(cache.ActiveRegionMask_));
        if (SD::RegionSchemaCellCount() * cache.ActiveRegionCount_ > ADS::APC_INDEX_BOUND_SENTINAL) 
        {
            return false;
        }
        cache.MatrixViewRowCellCount_ = static_cast<uint32_t>(cache.ActiveRegionCount_ * SD::RegionSchemaCellCount());
        cache.EdgeTableRecordWidth_ = cache.HasRelationDomains() ? EB::EdgeTableRecordWidth(cache.MaxDirectParentsPerAxis_) : 0;
        cache.RegionAlignmentCellCount_ = SD::REGION_ALIGNMENT_CELLS;

        auto& segments = DefaultSegments;
        segments = {};
        uint64_t cursor = CFC::DefaultFabricAlignment16Cell(CFC::FABRIC_UNIT_COUNT);

        const auto Place___ = [&](FS segment, uint64_t count, uint64_t width) noexcept -> bool
        {
            const std::optional<uint64_t> aligned_end = AlignedLayoutEnd(cursor, count, width);
            if (!aligned_end) return false;
            CFC::FabricSegmentBounds& bounds = segments[static_cast<size_t>(segment)];
            bounds = {
                cursor, 
                cursor + (count * width),
                segment,
                true
            };
            cursor = *aligned_end;
            return true;
        };

        if (!Place___(FS::SLAB_RECORD_MAP, CFC::RECORD_BOOK_INTERNAL_SEGMENT_COUNT, CFC::RECORD_BOOK_WIDTH)) return false;
        // Preserve established structural cache-line placement after the record-book shrink.
        cursor = std::max<uint64_t>(cursor, 512u / sizeof(uint64_t));
        if (
            !Place___(FS::VALUE_PARENT_EDGE_TABLE_H, cache.RelationRowCount(FS::VALUE_PARENT_EDGE_TABLE_H), cache.EdgeTableRecordWidth_) ||
            !Place___(FS::MATRIX_VIEW_TABLE, cache.LayoutMatrixCellCount_, 1) ||
            !Place___(FS::VOLATILE_PARENT_EDGE_TABLE_V, cache.RelationRowCount(FS::VOLATILE_PARENT_EDGE_TABLE_V), cache.EdgeTableRecordWidth_) ||
            !Place___(FS::APC_HANDLE_TABLE, cache.CountOfAPC_, HandleOfAPCStatic::HANDLE_TABLE_WIDTH) ||
            !Place___(FS::WORK_QUEUE, cache.CountOfAPC_, CFC::WORK_RECORD_WIDTH_OF_FABRIC) ||
            !InitModelDescription_(cache, segments, cursor)
        ) 
        {
            return false;
        }
        cursor = std::max<uint64_t>(cursor, CFC::DEFAULT_FABRIC_CONTROLIO_LENGTH);
        if (numerical_cells == 0 ||!Place___(FS::SEGMENT_POOL,numerical_cells, 1)) return false;
        InitHotCache_(cache, segments);
        return true;
    }

    bool StorageAllocationDef::MatchesLayout(const CFC::FabricCache& actual, const CFC::FabricCache& expected) noexcept
    {
        return
            actual.RecordBookBeginIndex_ == expected.RecordBookBeginIndex_ &&
            actual.RecordBookEndIndex_ == expected.RecordBookEndIndex_ &&
            actual.MatrixViewTableBeginIndex_ == expected.MatrixViewTableBeginIndex_ &&
            actual.HorizontalEdgeBeginIdx_ == expected.HorizontalEdgeBeginIdx_ &&
            actual.VerticalEdgeBeginIdx_ == expected.VerticalEdgeBeginIdx_ &&
            actual.HandleTableBeginIndex_ == expected.HandleTableBeginIndex_ &&
            actual.ModelDiaphragm_.LocalDirectoryBeginIdx_ == expected.ModelDiaphragm_.LocalDirectoryBeginIdx_ &&
            actual.ModelDiaphragm_.DirectoryCellCount_ == expected.ModelDiaphragm_.DirectoryCellCount_ &&
            actual.SegmentPoolBegin_ == expected.SegmentPoolBegin_ &&
            actual.SlabCellCount_ == expected.SlabCellCount_ &&
            actual.EdgeTableRecordWidth_ == expected.EdgeTableRecordWidth_ &&
            actual.MatrixViewRowCellCount_ == expected.MatrixViewRowCellCount_ &&
            actual.ActiveRegionCount_ == expected.ActiveRegionCount_ &&
            actual.RegionAlignmentCellCount_ == expected.RegionAlignmentCellCount_;
    }

    bool StorageAllocationDef::ValidateFabricCache(const CFC::FabricCache& cache) noexcept
    {
        if (
            cache.ModelDiaphragm_.DynamicsRevision_ == UNSIGNED_ZERO ||
            cache.SegmentPoolBegin_ >= cache.SlabCellCount_
        ) 
        {
            return false;
        }
        auto expected = cache;
        StorageAllocationDef planner;
        return planner.BuildStorage(expected, (cache.SlabCellCount_ - cache.SegmentPoolBegin_)) && 
            MatchesLayout(cache, expected);
    }

    std::optional<uint64_t> StorageAllocationDef::AlignedLayoutEnd(uint64_t begin, uint64_t count, uint64_t cells_per_entry) noexcept
    {
        if (begin > MAX_LAYOUT_CELLS || 
            (cells_per_entry && count > (MAX_LAYOUT_CELLS - begin) / cells_per_entry)) 
        {
            return std::nullopt;
        }
        const uint64_t end = begin + (count * cells_per_entry);
        constexpr uint64_t alignment = 16;
        const uint64_t padding = (alignment - (end % alignment)) % alignment;
        if (padding > (MAX_LAYOUT_CELLS - end)) return std::nullopt;
        return end + padding;
    }

    bool StorageAllocationDef::ValidateSlotGeometry(uint32_t cells, uint16_t mask, uint32_t batch) noexcept
    {
        return ADS::IsCapacityOfAPCValid(cells) &&
            cells % SD::REGION_ALIGNMENT_CELLS == UNSIGNED_ZERO &&
            mask != UNSIGNED_ZERO && 
            !(mask & ~ADS::ValidRegionMask()) && batch != UNSIGNED_ZERO;
    }

    bool StorageAllocationDef::PlanSlotLayouts(std::span<const CFC::SlotLayoutGroup> groups, CFC::FabricCache& cache, uint64_t& cells) 
    {
        uint64_t total_slots = 0;
        uint64_t matrix_cells = 0;
        cells = 0;
        if (groups.empty()) return false;
        std::array<uint32_t, 2> relation_counts{};
        for (const CFC::SlotLayoutGroup& group : groups) 
        {
            if (!IsSupportedSlotCount(total_slots + group.SlotCount) || group.SlotCount == 0 ||
                !ValidateSlotGeometry(group.CellCapacity, group.RegionMask, group.BatchCapacity) ||
                (group.ReservedFor != GMI::NO_MODEL && !GMI::IsModelIdValid(group.ReservedFor))
            ) return false;
            const uint64_t row_cells = std::popcount(group.RegionMask) * SD::RegionSchemaCellCount();
            if (group.SlotCount > (MAX_LAYOUT_CELLS - cells) / group.CellCapacity ||
                group.SlotCount > (MAX_LAYOUT_CELLS - matrix_cells) / row_cells
            ) return false;
            total_slots += group.SlotCount;
            uint8_t domains = group.Domains.Available(FabricSegments::VALUE_PARENT_EDGE_TABLE_H) ? 1 : 0;
            domains = group.Domains.Available(FabricSegments::VOLATILE_PARENT_EDGE_TABLE_V) ? domains + 1 : domains;
            if (domains > 2) return false;
            for (unsigned domain = 0; domain < relation_counts.size(); ++domain)
                if ((domains & (1u << domain)) != 0) relation_counts[domain] += group.SlotCount;
            cells += uint64_t{group.SlotCount} * group.CellCapacity;
            matrix_cells += uint64_t{group.SlotCount} * row_cells;
        }
        cache.CountOfAPC_ = static_cast<uint32_t>(total_slots);
        cache.LayoutMatrixCellCount_ = matrix_cells;
        if (relation_counts[0] == 0 && relation_counts[1] == 0) cache.MaxDirectParentsPerAxis_ = 0;
        if (cache.HasRelationDomains() && (relation_counts[0] != total_slots || relation_counts[1] != total_slots))
        {
            cache.FormateVersion_ = CFC::FORMAT_VERSION;
            cache.PerAPCRuntimeCellCount_ = relation_counts[0];
            cache.MatrixBatchCapacity_ = relation_counts[1];
        }
        return true;
    }


}