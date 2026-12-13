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
        if (
            cache.CountOfAPC_ == UNSIGNED_ZERO ||
            !ADS::ValidateSlotIdx(cache.CountOfAPC_) ||
            !ADS::IsCapacityOfAPCValid(cache.PerAPCRuntimeCellCount_) ||
            cache.PerAPCRuntimeCellCount_ % SD::REGION_ALIGNMENT_CELLS != UNSIGNED_ZERO ||
            !EB::IsValidConfigurableParentCapacity(cache.MaxDirectParentsPerAxis_, cache.CountOfAPC_) ||
            !EB::IsBoundedRelationLocatorSize(cache.MaxDirectParentsPerAxis_, cache.CountOfAPC_) ||
            cache.ActiveRegionMask_ == UNSIGNED_ZERO ||
            (cache.ActiveRegionMask_ & ~ADS::ValidRegionMask()) ||
            cache.MatrixBatchCapacity_ == UNSIGNED_ZERO ||
            cache.ModelDiaphragm_.ModelCount_ == GMI::MAX_MODEL_COUNT ||
            cache.ModelDiaphragm_.DynamicsRevision_ == UNSIGNED_ZERO
        ) 
        {
            return false;
        }
        return true;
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


        const uint64_t directory_begin = cursor;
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
        cursor = CFC::DefaultFabricAlignment16Cell(model_bounds.EndIndex);
        return cursor > LIMIT_OF_CELL_COUNT ? false : true;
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


    bool StorageAllocationDef::BuildStorage(CFC::FabricCache& cache) noexcept
    {
        using FS = FabricSegments;

        if (!FabCacheValid(cache)) return false;

        cache.ActiveRegionCount_ = static_cast<uint8_t>(std::popcount(cache.ActiveRegionMask_));
        if (SD::RegionSchemaCellCount() * cache.ActiveRegionCount_ > ADS::APC_INDEX_BOUND_SENTINAL) 
        {
            return false;
        }
        cache.MatrixViewRowCellCount_ = static_cast<uint32_t>(cache.ActiveRegionCount_ * SD::RegionSchemaCellCount());
        cache.EdgeTableRecordWidth_ = EB::EdgeTableRecordWidth(cache.MaxDirectParentsPerAxis_);
        cache.RegionAlignmentCellCount_ = SD::REGION_ALIGNMENT_CELLS;

        auto& segments = DefaultSegments;
        segments = {};
        uint64_t cursor = CFC::DefaultFabricAlignment16Cell(CFC::FABRIC_UNIT_COUNT);

        const auto Place___ = [&](FS segment, uint64_t count, uint64_t width) noexcept -> bool
        {
            if (
                width > UNSIGNED_ZERO &&
                ((LIMIT_OF_CELL_COUNT - cursor) / width) < count
            ) 
            {
                return false;
            }
            CFC::FabricSegmentBounds& bounds = segments[static_cast<size_t>(segment)];
            bounds = {
                cursor, 
                cursor + (count * width),
                segment,
                true
            };
            cursor = CFC::DefaultFabricAlignment16Cell(bounds.EndIndex);
            return cursor <= LIMIT_OF_CELL_COUNT;
        };

        if (!Place___(FS::SLAB_RECORD_MAP, CFC::RECORD_BOOK_INTERNAL_SEGMENT_COUNT, CFC::RECORD_BOOK_WIDTH)) return false;
        // Preserve established structural cache-line placement after the record-book shrink.
        cursor = std::max<uint64_t>(cursor, 512u / sizeof(uint64_t));
        if (
            !Place___(FS::VALUE_PARENT_EDGE_TABLE_H, cache.CountOfAPC_, cache.EdgeTableRecordWidth_) ||
            !Place___(FS::MATRIX_VIEW_TABLE, cache.CountOfAPC_, cache.MatrixViewRowCellCount_) ||
            !Place___(FS::VOLATILE_PARENT_EDGE_TABLE_V, cache.CountOfAPC_, cache.EdgeTableRecordWidth_) ||
            !Place___(FS::APC_HANDLE_TABLE, cache.CountOfAPC_, HandleOfAPCStatic::HANDLE_TABLE_WIDTH) ||
            !Place___(FS::WORK_QUEUE, cache.CountOfAPC_, CFC::WORK_RECORD_WIDTH_OF_FABRIC) ||
            !InitModelDescription_(cache, segments, cursor)
        ) 
        {
            return false;
        }
        cursor = std::max<uint64_t>(cursor, CFC::DEFAULT_FABRIC_CONTROLIO_LENGTH);
        if (!Place___(FS::SEGMENT_POOL, cache.CountOfAPC_, cache.PerAPCRuntimeCellCount_)) return false;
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
        const uint64_t supplied_cell_count = cache.SlabCellCount_;
        if (
            cache.FormateVersion_ != CFC::FORMAT_VERSION ||
            cache.SegmentPoolDiskByteOffset_ != UNSIGNED_ZERO ||
            cache.ModelDiaphragm_.DynamicsRevision_ == UNSIGNED_ZERO ||
            cache.SlabCellCount_ != supplied_cell_count
        ) 
        {
            return false;
        }
        auto expected = cache;
        StorageAllocationDef planner;
        return planner.BuildStorage(expected) && MatchesLayout(cache, expected);
    }

}