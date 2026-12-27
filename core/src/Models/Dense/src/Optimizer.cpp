// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "../Optimizer.hpp"

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    using namespace ComputerDetail;

    template<class Scalar>
    void ValidateOptimizer(const OptimizerDense& settings)
    {
        Require(settings.Lr >= 0 && settings.Lr <= std::numeric_limits<Scalar>::max() &&
                (settings.Lr == 0 || static_cast<Scalar>(settings.Lr) > 0) &&
                settings.Beta1 >= 0 && settings.Beta1 < 1 && settings.Beta2 >= 0 && settings.Beta2 < 1 &&
                std::isfinite(settings.Epsilon) && settings.Epsilon > 0 &&
                (settings.Kind == OptimizerKindDense::Adam ||
                 (settings.Kind == OptimizerKindDense::SGD && !settings.LocalAdamAge)),
                "Invalid Dense optimizer settings.");
        if (settings.Kind == OptimizerKindDense::Adam)
        {
            (void)BasicParameterUpdateKernels<Scalar>::AdamStep(settings, 1);
        }
    }

    template<class Scalar>
    BasicParameterUpdate<Scalar>::BasicParameterUpdate(const OptimizerDense& settings, uint64_t step) :
        Settings_(settings)
    {
        if (settings.Kind == OptimizerKindDense::Adam && !settings.LocalAdamAge) Global_ = Coefficients(step);
    }

    template<class Scalar>
    AdamCoefficients<double> BasicParameterUpdate<Scalar>::Coefficients(uint64_t age) const 
    {
        return BasicParameterUpdateKernels<Scalar>::AdamStep(Settings_, age);
    }

    template<class Scalar>
    void BasicParameterUpdate<Scalar>::Apply(Math &math, ParamKarnels &karnels, Tensor weight, const Tensor &gradient, 
        Tensor first, Tensor second, std::span<const uint64_t> ages) const
    {
        if (Settings_.Kind == OptimizerKindDense::SGD)
        {
            math.SGD(weight, gradient, Settings_.Lr);
            return;
        }
        if (!Settings_.LocalAdamAge) 
        {
            karnels.Adam(weight, first, second, gradient, Global_);
        }
        weight = weight.Flat();
        first = first.Flat();
        second = second.Flat();
        const BasicDenseTensor<Scalar> flat_gradient = gradient.Flat();
        Require(ages.size() == static_cast<size_t>(weight.Columns()), "Invalid optimizer age geometry");
        for (size_t start = 0; start < ages.size();) 
        {
            size_t end = start + 1;
            while (end < ages.size() && ages[end] == ages[start]) end++;
            const size_t count = end - start;
            karnels.Adam(weight.Slice(false, start, count), first.Slice(false, start, count),
                second.Slice(false, start, count), flat_gradient.Slice(false, start, count), 
                Coefficients(ages[start] + 1));
            start = end;
        }
    }

    template<class Scalar>
    void BasicParameterUpdate<Scalar>::Apply(ParamKarnels &karnels, std::span<const UpdateBlock> block) const
    {
        karnels.Apply(block, Settings_.Lr, 
            Settings_.Kind == OptimizerKindDense::Adam ? &Global_ : nullptr);
    }
}

namespace BidirectionalInMemGraph::GMI::Dense::Training 
{
    template<class Scalar>
    BasicOptimizer<Scalar>::BasicOptimizer(OptimizerDense settings, const TrainingCheckpointDense_t<Scalar>* restore) :
        Settings_(settings)
    {
        ValidateOptimizer<Scalar>(settings);
        if (!restore) return;
        Require(restore->Optimizer == settings && restore->Step == restore->Fabric.ParameterEpoch, 
            "Dense checkpoint optimizer settings or step differ");
        Step_ = restore->Step;
        const std::vector<MomentImageDense<Scalar>>& moments = restore->Moments;
        const bool adam_state = settings.Kind == OptimizerKindDense::Adam && Step_ != 0;
        Require(moments.size() == (adam_state ? restore->Fabric.Regions.size() : 0), 
            "Dense checkpoint optimizer region count differs.");
        for (size_t i = 0; i < moments.size(); i++) 
        {
            const size_t capacity = restore->Fabric.Regions[i].Bytes.size() / sizeof(Scalar);
            const MomentImageDense<Scalar>& value = moments[i];
            Require(value.First.size() == capacity && value.Second.size() == capacity &&
                value.Ages.size() == (settings.LocalAdamAge ? capacity : 0), 
                "Dense checkpoint optimizer geometry differs or moments are missing");
            for (const uint64_t age : value.Ages) Require(age <= Step_, "Invalid dense checkpoint Adam age.");
        } 
        Restore_ = moments;
    }

    template<class Scalar>
    void BasicOptimizer<Scalar>::UploadAdam_(const DensePass &pass, Memory &memory)
    {
        std::vector<Moments> regions;
        regions.reserve(pass.Regions.size());
        for (size_t i = 0; i < pass.Regions.size(); i++) 
        {
            const size_t count = pass.Regions[i].Bytes / sizeof(Scalar);
            BasicDenseTensor<Scalar> first = memory.Empty(1, count, Restore_.empty());
            BasicDenseTensor<Scalar> second = memory.Empty(1, count, Restore_.empty());
            std::vector<uint64_t> ages;
            if (!Restore_.empty()) 
            {
                memory.Copy(first, memory.Upload(Restore_[i].First, 1, count));
                memory.Copy(second, memory.Upload(Restore_[i].second, 1, count));
                ages = Restore_[i].Ages;
            }
            else if (Settings_.LocalAdamAge) ages.resize(count);
            regions.push_back({std::move(first), std::move(second), std::move(ages)});
        }
        // A device upload borrows the checkpoint vectors until the queue finishes.
        if (!Restore_.empty()) memory.Wait();
        Regions_ = std::move(regions);
        Restore_.clear();
    }

    template<class Scalar>
    void BasicOptimizer<Scalar>::Apply(const DensePass &pass, const BasicLayout<Scalar> &layout, std::span<const uint32_t> parameter_ids, 
        std::span<const Tensor> gradiants, Memory &memory, Math &math, ParamKarnels &karnels, std::span<const Tensor> packed)
    {
        Require(Step_ != FABRIC_CELL_SENTINAL && parameter_ids.size() == gradiants.size(), 
            "Invalid dense optimizer step or gradient count");
        const bool adam = Settings_.Kind == OptimizerKindDense::Adam;
        Require(packed.empty() || (CanMirror() && packed.size() == layout.Tiles.size()), 
            "Invalid packed optimizer mirror");
        if (adam && Regions_.empty()) UploadAdam_(pass, memory);

        Blocks_.clear();
        GradientOwners_.clear();
        GradientOwners_.reserve(gradiants.size());
        const BasicParameterUpdate<Scalar> update(Settings_, Step_ + 1);
        for (size_t i = 0; i < parameter_ids.size(); i++) 
        {
            CheckGradient(pass.Model.DenseIR.Tensors[parameter_ids[i]], gradiants[i]);
            const Tensor flat = memory.Contiguous(gradiants[i]).Flat();
            const uint32_t parameter = parameter_ids[i];
            if (!Settings_.LocalAdamAge) 
            {
                for (const typename BasicLayout<Scalar>::UpdateGroup& group : layout.Updates[parameter]) 
                {
                    const size_t physical_extent = (pass.Regions[group.Region].Bytes / sizeof(Scalar)) - group.PhysicalOffset;
                    Scalar* weight = static_cast<Scalar*>(pass.WriteRegion(group.Region) + group.PhysicalOffset);
                    const Tensor data = memory.BorrowWritable(weight, group.Rows, group.Columns, 
                        group.PhysicalStride, physical_extent, flat.Device());
                    const Tensor gradient = flat.Slice(false, group.LogicalOffset, 
                        group.Rows * group.Columns).Reshape(group.Rows, group.Columns);
                    UpdateBlock block{data, gradient, {}, {}};
                    if (adam) 
                    {
                        const Moments& region = Regions_[group.Region];
                        block.First = region.First.PitchedSlice(group.PhysicalOffset, group.Rows, 
                            group.Columns, group.PhysicalStride);
                        block.Second = region.Second.PitchedSlice(group.PhysicalOffset, group.Rows, 
                            group.Columns, group.PhysicalStride);
                    }
                    Blocks_.push_back(std::move(block));
                }
                // The compact copy may own its allocation. Preserve it until all grouped views have submitted their last consumer.
                GradientOwners_.push_back(flat);
                continue;
            }

            for (const typename BasicLayout<Scalar>::Binding& binding : layout.Bindings[parameter]) 
            {
                Scalar* pointer = static_cast<Scalar*>(pass.WriteRegion(binding.Region)) + binding.PhysicalOffset;
                const Moments& region = Regions_[binding.Region];
                update.Apply(math, karnels, 
                    Memory::BorrowWritable(pointer, 1, binding.Count, binding.Count, binding.Count, flat.Device()),
                    flat.Slice(false, binding.LogicalOffset, binding.Count),
                    region.First.Slice(false, binding.PhysicalOffset, binding.Count),
                    region.Second.Slice(false, binding.PhysicalOffset, binding.Count),
                    std::span<const uint64_t> {region.Ages}.subspan(binding.PhysicalOffset, binding.Count)
                );
            }
        }

        if (!Settings_.LocalAdamAge) update.Apply(karnels, Blocks_); 
        Blocks_.clear();
        GradientOwners_.clear();
        if (Settings_.LocalAdamAge) 
        {
            for (const size_t id : parameter_ids) 
            {
                for (const typename BasicLayout<Scalar>::Binding& binding : layout.Bindings[id]) 
                {
                    for (size_t i = 0; i < binding.Count; i++) 
                        Regions_[binding.Region].Ages[binding.PhysicalOffset + i]++;
                }
            }
        }
        Step_++;
    }

    template<class Scalar>
    void BasicOptimizer<Scalar>::Capture(TrainingCheckpointDense_t<Scalar> &checkpoiunt, Memory &memory) const
    {
        checkpoiunt.Optimizer = Settings_;
        checkpoiunt.Step = Step_;
        if (!Restore_.empty()) {checkpoiunt.Moments = Restore_; return;}
        checkpoiunt.Moments.resize(Regions_.size());
        try 
        {
            for (size_t i = 0; i < Regions_.size(); i++) 
            {
                const Moments& region = Regions_[i];
                MomentImageDense<Scalar>& image = checkpoiunt.Moments[i];
                Download(memory, region.First, image.First);
                Download(memory, region.Second, image.Second);
                image.Ages = region.Ages;
            }
            memory.Wait();
        }
        catch (...)
        {
            try {memory.Wait();} catch (...) {}
            throw;
        }
    }

    template void ValidateOptimizer<float>(const OptimizerDense&);
    template void ValidateOptimizer<double>(const OptimizerDense&);

    template class BasicOptimizer<float>;
    template class BasicOptimizer<double>;
    template class BasicParameterUpdate<float>;
    template class BasicParameterUpdate<double>;
}