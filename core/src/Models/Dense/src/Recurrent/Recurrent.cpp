// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#include "Providers.cpp"

namespace BidirectionalInMemGraph::GMI::Dense
{
    size_t RecurrentShape::ParameterCount() const
    {
        Require(Layers && Layers - 1 <= (SIZE_MAX - FIRST_LP) / EXTRA_LP, "Invalid recurrent layer count.");
        return FIRST_LP + (Layers -1) * EXTRA_LP;
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(RecurrentShape shape, size_t width, const RecurrentValues<Scalar>& parameters,
                                       OptimizerDense optimizer, uint64_t seed)
        : RecurrentTrainerImpl(shape, width, parameters, optimizer, seed, DenseMathBackend::OneMathCPU)
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(RecurrentShape shape, size_t width, const RecurrentValues<Scalar>& parameters,
                                       OptimizerDense optimizer, uint64_t seed, DenseMathBackend backend)
        : State_(std::make_unique<StateRnn>(Initialize(shape, width, parameters, optimizer, seed), backend))
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint)
        : RecurrentTrainerImpl(checkpoint, DenseMathBackend::OneMathCPU)
    {}

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend)
        : State_(std::make_unique<StateRnn>(checkpoint, backend))
    {}

    template<class Scalar>
    RecurrentFabricPlan RecurrentTrainerImpl<Scalar>::PlanFabric(const RecurrentCheckpoint_t<Scalar>& checkpoint,
        GMI::ModelId model, std::span<const uint32_t> slots)
    {
        const auto image = Validate(checkpoint);
        return Training::BasicRecurrentStorage<Scalar>::Plan(ParameterRegions(image), model, slots);
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::RecurrentTrainerImpl(std::shared_ptr<APCFinilizer> fabric, GMI::ModelId model,
        const RecurrentCheckpoint_t<Scalar>& checkpoint, DenseMathBackend backend)
    {
        Require(fabric && GMI::IsModelIdValid(model), "An installed recurrent Fabric model is required.");
        State_ = std::make_unique<StateRnn>(checkpoint, backend, std::move(fabric), model);
    }

    template<class Scalar>
    RecurrentTrainerImpl<Scalar>::~RecurrentTrainerImpl() = default;

    template<class Scalar>
    size_t RecurrentTrainerImpl<Scalar>::ActiveWidth() const
    {
        std::lock_guard lock(State_->Mutex);
        return State_->Image.Active.size();
    }

    template<class Scalar>
    RecurrentActiveState RecurrentTrainerImpl<Scalar>::ActiveState() const
    {
        std::lock_guard lock(State_->Mutex);
        State_->RequireHealthy();
        const RecurrentCheckpoint_t<Scalar>& image = State_->Image;
        return {image.Revision, image.Update, image.Active, State_->ParameterStorage.Regions()};
    }

    template<class Scalar>
    RecurrentResult_t<Scalar> RecurrentTrainerImpl<Scalar>::Run(const RecurrentBatch_t<Scalar>& batch, 
        DenseRunMode mode, bool return_outputs, bool last_prediction_only, bool return_loss, bool return_hidden)
    {
        
    }
}